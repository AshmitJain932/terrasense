# TerraMind AI: Competitive Analysis

*Phase 0 research, compiled 2026-12-05. All claims about third parties come from public sources (linked).
Most of these sources are vendor marketing or trade press. Where a vendor publishes no accuracy, calibration or
validation methodology, this document says **"not publicly documented"**. That phrase records missing
evidence. It does not claim the capability is absent.*

## 0. Naming risk (action required)

**"TerraMind" is already the name of an open-source Earth-observation foundation model.** IBM and ESA released
it in April 2025 ([IBM blog](https://researcher.watson.ibm.com/blog/terramind-esa-earth-observation-model),
[ESA](https://www.esa.int/Applications/Observing_the_Earth/ESA_and_IBM_collaborate_on_TerraMind),
[arXiv 2504.11171](https://arxiv.org/abs/2504.11171),
[Hugging Face](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base)). It is well known in exactly
this domain. We kept the name because the brief asked for it. Before any commercial launch, a trademark search
and a possible rename are strongly advised. The IBM/ESA model may also be useful to *us* as a candidate
backbone (see TECHNICAL_FEASIBILITY.md §4).

## 1. Company-by-company summary

| Company | Segment | Products (public) | Sensors / data | Publicly documented technical approach | What we could not find publicly |
|---|---|---|---|---|---|
| **Planet Labs** | Upstream + platform | Planet Insights Platform (launched Apr 2024; merges Planet data with Sentinel Hub analytics), Analytic Feeds incl. Building & Road Change Detection, Planetary Variables | PlanetScope (~3 m daily), SkySat (sub-metre), Pelican, plus hosted Sentinel/Landsat through Sentinel Hub | ML change detection and alerts; weekly building/road change feeds; multi-collection layer fusion (e.g. NDVI from S1+S2) ([product](https://planet.com/products/planet-insights-platform/discover), [docs](https://docs.planet.com/platform/get-started/analyze-data/), [Pulse](https://www.planet.com/pulse/planet-insights-platform/)) | Per-alert calibrated probabilities; independent accuracy benchmarks for change feeds; abstention behaviour |
| **BlackSky** | Upstream (high-revisit VHR) + analytics | Spectra platform; Gen-3 (35 cm, NIIRS 5+, hourly revisit claims); Enhanced Site Monitoring | Own Gen-2/Gen-3 optical; fuses third-party sources | AI object detection (>35 object types), change, damage and anomaly detection; NGA Luno A order for automated general change detection (Sep 2025); IARPA SMART infrastructure ([tech](https://blacksky.com/technology/), [Gen-3](https://blacksky.com/gen-3/), [Luno A](https://blacksky.com/press-releases/blacksky-wins-nga-luno-a-delivery-order-for-ai-enabled-change-detection/), [Smartflow arXiv 2506.03022](https://arxiv.org/html/2506.03022v1)) | Published accuracy for Gen-3 change detection; uncertainty methodology |
| **Vantor (formerly Maxar Intelligence, renamed 1 Oct 2025)** | Upstream VHR + platform | Tensorglobe (AI spatial-intelligence platform), Sentry persistent monitoring (launched Jun 2025, Maxar era); NGA Luno A/B | WorldView-class VHR; 250+ PB archive | ML monitoring of "hundreds of global sites" for change and anomalies; multi-constellation automated change detection under Luno B (Feb 2026) ([BusinessWire rebrand](https://www.businesswire.com/news/home/20251001760322/en/Vantor-Rebrands-from-Maxar-Intelligence-Unveils-AI-Powered-Platform), [Sentry](https://www.businesswire.com/news/home/20250625291245/en/), [product architecture](https://vantor.com/blog/your-guide-to-the-vantor-product-architecture/)) | Calibration and false-alarm metrics; evidence-chain format |
| **SatSure** (India) | Downstream analytics | Sparta (analytics-ready data products / APIs, 2021), Skies (infrastructure change detection on high-res imagery), Sage (agri spatial intelligence) | Multi-source optical/SAR (mostly public plus commercial tasking) | Ag (crop intensity, irrigation), BFSI risk, infra change detection ([Sparta](https://satsure.co/product-sparta.html), [SSPI](https://www.sspi.org/cpages/satsure-ag)) | Accuracy and validation methodology for Skies. We found **no** product called "Saarthi" and assume nothing about one. |
| **Suhora** (India) | Downstream multi-sensor SaaS | SPADE subscription platform | Aggregates 250+ satellites (SAR, optical, thermal, hyperspectral; AIS/RF in some material); added Azista AFR1 | Multi-sensor tasking and analytics; defence-first, then disaster and insurance ([NewSpace Tracker](https://newspacetracker.com/company/suhora-technologies/), [CXOToday](https://cxotoday.com/media-coverage/suhora-onboards-azista-industries-afr-satellite-data-to-enhance-indigenized-data-access/), [GSI 2025 deck](https://geospatialworld.net/gsi/2025/presentations/defence-and-internal-security/day1/session2/multi-domain-operations-intelligence-technology-in-action-gsi2025-amit-kumar.pdf)) | How cross-sensor disagreement is handled; analytic accuracy |
| **GalaxEye** (India) | Upstream (sensor innovation) | Mission Drishti, launched 3 May 2026 on Falcon 9, billed as the first commercial "OptoSAR" satellite (co-located multispectral + SAR on one bus); ≥10-satellite constellation planned | Co-registered optical + SAR | Hardware-level optical/SAR fusion ([SatNews](https://satnews.com/2026/05/03/galaxeye-successfully-launches-mission-drishti-optosar-satellite/), [AIM](https://analyticsindiamag.com/ai-news/bengaluru-based-galaxeye-launches-mission-drishti-worlds-first-optosar-satellite)) | Analytics stack; data access terms. The "world's first" claim is self-reported. |
| **Satellogic** | Upstream (low-cost sub-metre) | Aleph platform/API (archive, tasking, feasibility), Aleph Observer persistent monitoring, NextGen VHR platform | 70 cm native, 50 cm super-resolution; multispectral and hyperspectral | Digitally signed deliveries; ~$10/km² tasking listed; ~4 h rapid response ([products](https://satellogic.com/products/), [Aleph datasheet](https://satellogic.com/wp-content/uploads/2024/11/Satellogic_Aleph-Platform-Data-Sheet-Nov2024-web.pdf), [dev portal](https://developers.satellogic.com/)) | Change-analytics accuracy |
| **SkyServe** (India) | Edge / on-orbit compute | STORM (onboard processing: cloud and water removal, smart discard, compression), SURGE (ground model dev) | Hardware-agnostic; flown on D-Orbit ION, Loft Orbital, SatRevolution cubesat | Onboard DL inference; tested NASA JPL models in orbit ([SatNews](https://satnews.com/2024/04/22/d-orbit-announces-on-orbit-edge-computing-collaboration-with-skyserve-storm/), [satsearch](https://satsearch.co/products/skyserve-storm)) | Onboard model accuracy; ground-truth validation |

### Observations across the group

1. **Every incumbent markets "AI change detection"**. Planet, BlackSky, Vantor and SatSure (Skies) all do. Plain change
   detection is therefore **not** a differentiator.
2. **Incumbents' moats are data.** Planet, BlackSky, Vantor, Satellogic and GalaxEye own sensors and archives. A new
   entrant without satellites cannot compete on resolution, revisit or archive depth.
3. **For none of these products did we find public calibration statistics.** That means no expected calibration error,
   no risk–coverage curves, and no false-alarm rates per km² under clouds or seasonality. Government procurement
   (NGA Luno, IARPA SMART) evaluates performers, but the results are mostly unpublished.
4. Multi-sensor fusion is a stated direction for everyone: Suhora aggregates, GalaxEye co-locates at the hardware
   level, Planet fuses S1+S2 layers. How each one treats **sensor disagreement** is not publicly documented.

## 2. Open-source landscape (what a new entrant gets for free)

| Project | Capability | Relevance |
|---|---|---|
| [TorchGeo](https://github.com/microsoft/torchgeo) | Geospatial datasets, samplers, pretrained weights incl. OSCD loader | Data loading and baselines |
| [TerraTorch](https://github.com/IBM/terratorch) + IBM/ESA TerraMind, Prithvi | Fine-tuning of geospatial foundation models (GFMs) | Candidate backbones |
| [PANGAEA-bench](https://github.com/VMarsocci/pangaea-bench) | GFM benchmark incl. change detection (xView2, SpaceNet 7). Finds that **GFMs do not consistently beat a supervised UNet** ([arXiv 2412.04204](https://arxiv.org/abs/2412.04204)) | Justifies starting from strong supervised baselines |
| [GeoWATCH (Kitware)](https://gitlab.kitware.com/computer-vision/geowatch) | IARPA SMART heavy-construction monitoring over multi-sensor time series ([WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Greenwell_WATCH_Wide-Area_Terrestrial_Change_Hypercube_WACV_2024_paper.html)) | Closest open prior art to "temporal earth memory" |
| CCDC / BFAST / LandTrendr / EWMACD | Pixel-level harmonic time-series change. Comparative studies show trade-offs: CCDC handles missing data best, EWMACD has fewer false changes, BFAST copes with noise ([Awty-Carroll 2019](https://mdpi.com/2072-4292/11/23/2779)) | **Prior art for seasonal baselines.** We must not claim seasonal modelling as novel. |
| s2cloudless, OmniCloudMask, CloudSEN12(+) | Cloud and shadow masks. DL methods generally beat rule-based ones; errors persist in hard regions ([CloudSEN12+](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11399688/), [OmniCloudMask](https://omnicloudmask.readthedocs.io/)) | Quality layer |
| STAC ecosystem (Earth Search, Planetary Computer, CDSE STAC) | Credential-free search and COG access for S2 L1C/L2A, S1 GRD/RTC, Landsat C2 L2, Copernicus DEM. Each one was verified reachable from our build environment on 2026-12-05. | Ingestion with no paid API |

## 3. Academic state of the art (abridged)

* **Benchmarks.** OSCD covers 24 Sentinel-2 city pairs (14 train / 10 test) with urban-change labels
  ([Daudt et al. 2018](https://arxiv.org/abs/1810.08468)). LEVIR-CD and S2Looking are VHR / building-level. xView2 covers damage.
  SpaceNet 7 is monthly urban change. Sen1Floods11 has 446 hand-labelled S1+S2 flood chips with a held-out Bolivia
  split ([Bonafilia 2020](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html)).
  OSCD scores are notoriously protocol-dependent (RGB vs. 13 bands, validation vs. test). Self-supervised methods
  report ~44–50 F1 on RGB ([SwiMDiff](https://arxiv.org/pdf/2401.05093)). **Cross-paper comparison is unreliable.**
  This is why we re-run every baseline ourselves under identical conditions.
* **Architectures.** FC-EF / FC-Siam-conc / FC-Siam-diff (Daudt 2018), BIT (Chen 2021), ChangeFormer (Bandara
  2022), SegFormer-based and GFM-based change heads.
* **Uncertainty in EO change detection.** This is an emerging area. Examples: CNES work comparing BNNs, ensembles and
  test-time augmentation with ECE and Brier score ([ICARS 2025](https://sciforum.net/paper/view/21653)); confidence networks for
  unsupervised deep change vector analysis (CVA) ([arXiv 2405.09896](https://arxiv.org/html/2405.09896v1)); SHRUG-FM
  reliability-aware GFMs with abstention ([arXiv 2511.10370](https://arxiv.org/pdf/2511.10370)); selective prediction on
  LEVIR-CD ([arXiv 2611.24190](https://arxiv.org/pdf/2611.24190)). The general theory is mature (calibrated selective
  classification, [arXiv 2208.12084](https://arxiv.org/pdf/2208.12084); conformal risk control). **Uncertainty and
  abstention are not new ideas.** Our contribution has to be systems integration plus rigorous object-level evaluation.

## 4. Where this leaves a new entrant

A non-satellite-owning entrant cannot win on pixels. It can only win on **what it does with pixels everyone can
access, and on how trustworthy its outputs are**:

* Reliability metrics that are published, reproducible and calibrated, which incumbents do not publish.
* Explicit separation of *model confidence*, *evidence quality* and *verification status*.
* Sensor-agnostic ingestion, so customers can bring Planet, Vantor, Satellogic or GalaxEye data later through
  adapters.
* Evidence chains auditable by third parties (provenance hashes, model versions, reviewer history).

See RESEARCH_GAP_ANALYSIS.md and PRODUCT_DIFFERENTIATION.md for the scored opportunities.
