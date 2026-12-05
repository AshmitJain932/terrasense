# Research Gap Analysis

The guiding question: *can a system detect change, understand its temporal context, verify it across sources,
quantify uncertainty, and abstain when evidence is insufficient?*

Each gap below is rated **Solved**, **Partially solved** or **Open**, based on the literature in
COMPETITIVE_ANALYSIS.md §3. "Open" means we found no convincing, reproducible solution with public evaluation. It
does not mean nobody has worked on it.

| # | Problem | Status | Evidence | Why it is still hard |
|---|---|---|---|---|
| G1 | Pixel-level bi-temporal change on VHR with in-distribution test data | Mostly solved | LEVIR-CD F1 > 0.9 in many papers | Saturated benchmark; tells you little about deployment |
| G2 | Change detection at 10 m (Sentinel-2) across unseen cities | **Partially solved** | OSCD F1 commonly reported in the 0.4–0.6 range; strongly protocol-dependent | Small labelled sets (14 training cities), label noise, mixed pixels |
| G3 | **Pseudo-change suppression** (phenology, illumination, clouds/shadows, misregistration) | Partially solved | Harmonic models (CCDC/BFAST) handle seasonality per pixel. DL bi-temporal models mostly ignore it. Cloud masks still fail in hard regions (CloudSEN12+). | Bi-temporal DL sees only two dates, so it cannot know what "normal" looks like |
| G4 | **Calibrated, object-level confidence** for change *events* (not pixels) | **Open** | Calibration work is pixel-level (ICARS 2025). Decision-makers act on objects or events. | No standard object-level calibration protocol; IoU-matching ambiguity |
| G5 | **Selective prediction / abstention** with a guaranteed risk target in EO change detection | Partially solved | SHRUG-FM; LEVIR-CD selective accuracy | Risk guarantees break under geographic shift |
| G6 | **Separating model confidence from evidence quality** (clouds, gaps, sensor agreement) in the output contract | **Open as a product practice** | No vendor publicly documents it | Needs a data model and a UI, not only a model |
| G7 | **Cross-sensor corroboration with independence accounting** | Open | Fusion papers optimise accuracy. They rarely ask whether two sensors agree *independently*. (Sen1Floods11 labels themselves were drawn using S1 and S2.) | Shared confounders (e.g. water-saturated soil looks like water in both modalities) |
| G8 | **Temporal persistence verification** (is the change still there next month?) | Partially solved | IARPA SMART / GeoWATCH tracks site progression; CCDC requires several consecutive anomalies | Trade-off between detection delay and false alarms is rarely reported |
| G9 | Geographic and seasonal generalisation | Open | PANGAEA: GFMs are not consistently better than a UNet; shift remains | Training sets have thin geographic coverage |
| G10 | Evidence traceability and reproducibility of operational EO analytics | Open as an engineering standard | Satellogic signs deliveries. Analytic provenance is not publicly documented. | Requires discipline across the whole pipeline |
| G11 | Grounded natural-language querying over geospatial evidence, with no fabricated observations | Open | General LLM RAG work; no EO-specific evaluation of hallucination we could find | LLMs paraphrase numbers, invent locations and merge sources |

## Gaps TerraMind targets first

The cheapest gaps to measure, the most valuable, and within reach of a team with no satellites:

1. **G3 + G8**: pseudo-change suppression with temporal persistence (Experiments 1 and 2).
2. **G4 + G5**: object-level calibrated confidence with abstention (Experiment 4).
3. **G6 + G10**: an output contract with three separate axes and a provenance chain (Experiment 6, the product core).
4. **G7**: cross-sensor agreement that records whether the evidence was independent (Experiment 3).
5. **G9**: honest geographic-shift reporting (Experiment 5).

## Hard problems we are explicitly *not* claiming to solve

* Sub-pixel change at 10 m. A 6 m wide road extension on Sentinel-2 is often below detectability.
* Change *attribution* (e.g. "construction caused by actor X"). This is out of scope and outside the safety
  envelope.
* Damage grading. That needs VHR imagery (xView2-like), which is not in the free data tier.
