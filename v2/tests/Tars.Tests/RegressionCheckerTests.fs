module Tars.Tests.RegressionCheckerTests

open System
open System.IO
open Xunit
open Tars.Cortex.WoTTypes
open Tars.Cortex

let private triadE = "French triad in E♭ major, standard tuning"   // mi flat
let private triadN = "French triad in E♮ major, standard tuning"   // mi natural

let private mkResult (goal: string) (output: string) (status: string) : WoTResult =
    let step =
        { NodeId = "n1"; NodeType = "Reason"; StartedAt = DateTime.UtcNow
          Status = Completed(output, 10L); Input = None; Output = Some output
          Confidence = None; TokensUsed = None }
    let plan =
        { Id = Guid.NewGuid(); Nodes = []; Edges = []; EntryNode = "n1"
          Metadata = { Kind = ChainOfThought; SourceGoal = goal; CompiledAt = DateTime.UtcNow
                       EstimatedTokens = None; EstimatedSteps = None }
          Policy = [] }
    { Output = output; Success = true
      Trace = { RunId = Guid.NewGuid(); Plan = plan; Steps = [ step ]
                StartedAt = DateTime.UtcNow; CompletedAt = None; FinalStatus = status }
      TriplesDelta = []; ToolsUsed = []
      Metrics = { TotalSteps = 1; SuccessfulSteps = 1; FailedSteps = 0; TotalTokens = 0
                  TotalDurationMs = 0L; BranchingFactor = 1.0; ConstraintScore = None }
      Warnings = []; Errors = []; CognitiveStateAfter = None }

/// Runs body with TARS_GOLDEN_DIR pointing at a temp dir (never the real .wot/goldens).
let private withTempGoldens (body: string -> unit) =
    let dir = Path.Combine(Path.GetTempPath(), "tars-golden-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory dir |> ignore
    let old = Environment.GetEnvironmentVariable "TARS_GOLDEN_DIR"
    Environment.SetEnvironmentVariable("TARS_GOLDEN_DIR", dir)
    try body dir
    finally
        Environment.SetEnvironmentVariable("TARS_GOLDEN_DIR", old)
        Directory.Delete(dir, true)

[<CollectionDefinition("GoldenDirEnv", DisableParallelization = true)>]
type GoldenDirEnv() = class end

[<Collection("GoldenDirEnv")>]
type RegressionCheckerTests() =

    [<Fact>]
    member _.``flat vs natural goals get distinct baseline identities``() =
        Assert.NotEqual<string>(RegressionChecker.goalToGoldenName triadE, RegressionChecker.goalToGoldenName triadN)

    [<Fact>]
    member _.``ASCII goal name is unchanged (legacy baselines stay addressable)``() =
        Assert.Equal("french_triad_in_e_major", RegressionChecker.goalToGoldenName "French triad in E major!")

    [<Fact>]
    member _.``natural goal does not match flat baseline``() =
        withTempGoldens (fun dir ->
            let flat = mkResult triadE "[55,58,63]" "Completed"
            Assert.True((RegressionChecker.maybePromoteToGolden flat triadE).IsSome)
            let files = Directory.GetFiles dir
            Assert.Single files |> ignore
            let before = File.ReadAllText files.[0]
            // natural goal: no baseline under its own identity -> no comparison, and flat file untouched
            Assert.True((RegressionChecker.checkRegression (mkResult triadN "[55,58,63]" "Completed") triadN).IsNone)
            Assert.Equal(before, File.ReadAllText files.[0]))

    [<Fact>]
    member _.``legacy lossy-slug baseline with different goal fails closed and is never overwritten``() =
        withTempGoldens (fun dir ->
            // Simulate an old approved baseline saved under the lossy slug for the flat goal.
            let legacyName = "french_triad_in_e_major_standard_tuning"
            let legacy = GoldenTraceStore.toCanonical (mkResult triadE "[55,58,63]" "Completed").Trace
            GoldenTraceStore.save legacyName legacy |> ignore
            let path = Path.Combine(dir, legacyName + ".golden.json")
            let before = File.ReadAllText path
            // ASCII lookalike goal collides with the legacy slug but has a different Goal string.
            let other = "french triad in e major standard tuning"
            let r = mkResult other "[55,58,63]" "Completed"
            let report = (RegressionChecker.checkRegression r other).Value
            Assert.True report.IsRegression
            Assert.Equal(RegressionChecker.Critical, report.Severity)
            Assert.Contains(report.StepChanges, fun c -> c.Field = "GoalIdentity")
            Assert.True((RegressionChecker.maybePromoteToGolden r other).IsNone)
            Assert.Equal(before, File.ReadAllText path))

    [<Fact>]
    member _.``same goal wrong notes passes structurally but is labelled structural-only``() =
        withTempGoldens (fun _ ->
            RegressionChecker.maybePromoteToGolden (mkResult triadE "[55,58,63]" "Completed") triadE |> ignore
            let wrong = mkResult triadE "[56,59,64]" "Completed"
            let report = (RegressionChecker.checkRegression wrong triadE).Value
            Assert.Equal("structural-only", report.Coverage)
            Assert.False report.IsRegression
            let text = RegressionChecker.formatReport report
            Assert.Contains("structural-only", text)
            Assert.DoesNotContain("[Regression PASS]", text))

    [<Fact>]
    member _.``structural status mismatch is still detected``() =
        withTempGoldens (fun _ ->
            RegressionChecker.maybePromoteToGolden (mkResult triadE "[55,58,63]" "Completed") triadE |> ignore
            let bad = mkResult triadE "[55,58,63]" "Failed"
            let report = (RegressionChecker.checkRegression bad triadE).Value
            Assert.True report.IsRegression
            Assert.Contains(report.StepChanges, fun c -> c.Field = "FinalStatus"))
