# AgenticDevice-GaN Architecture Description (Delivery Version)

> English | [中文（简体）](ARCHITECTURE.md)


> **Purpose**: An automated parameter extraction agent for GaN HEMT compact models (ASM-HEMT).
> Takes official `.pms` data as input and outputs a simulatable model card, parameter snapshot, and QA report.
> **Pluggable simulation engine**: HSPICE by default; other simulation engines can be used as optional backends.
> This document describes only delivery capabilities and contains no run logs, experiment records, internal addresses, or credentials.

---

## 1. One-Page Overview

| Dimension | Description |
|---|---|
| Orchestration | LangGraph `StateGraph`, 10 nodes forming a "perceive → plan → search → evaluate → deliver" loop |
| Data domains | IV, IG (gate leakage), CV, S-parameters; automatically enabled based on pages actually present in the data |
| Search | Bounded pattern search + joint small grid; J is used only for parameter selection and reachability checks |
| Cross-domain | ABCD: IV initial model → CV/IG initial model → cross-validation → full-domain fine-tuning |
| Constraints | Page-level guardrails, domain-level guardrails, cross-domain guardrails, hard feature guardrails; violations reject candidates |
| Decision-making | LLM handles semantic decisions, code handles numerical execution and hard constraints; rule-based fallback when LLM is unavailable |
| Delivery | Model card `.lib`, parameter snapshot `.json`, QA report, live status; supports checkpoint recovery and manual control |
| Scaling | Optional submodule: inherits main workflow checkpoint, multi-size × multi-temperature grouped measurement and weighted aggregation |

---

## 2. Layered Architecture

```mermaid
flowchart TB
    subgraph L1["Interaction Layer"]
        CLI["Command-line entry"]
        WEB["Web console<br/>Live logs · Status snapshots · Pause/Deliver"]
    end

    subgraph L2["Orchestration Layer"]
        G["LangGraph StateGraph<br/>10 nodes · Conditional routing · State persistence"]
    end

    subgraph L3["Intelligence Layer"]
        LLM["LLM planning and decision-making<br/>Features / Targets / Guardrails / Stage table / Mechanism hypotheses"]
        TOOLS["Controlled tools<br/>Equation lookup · Custom stage · Stage table revision"]
    end

    subgraph L4["Numerical Layer"]
        J["J parameter selection<br/>Sensitivity · Reachable range"]
        JG["Joint small grid<br/>Strongly coupled parameter pairs"]
        PS["Bounded pattern search<br/>Coordinate step · Step halving · Multi-start"]
        CV["Cross-validation<br/>Per-domain sensitivity · 3×3 grid"]
        PROBE["Mechanism probe<br/>Switch + companion parameters"]
        GATE["Domain gate / Domain lock<br/>Page-level and cross-domain guardrails"]
    end

    subgraph L5["Execution Layer"]
        BE["Simulation backend<br/>HSPICE (default)"]
        SSH["SSH / SCP file channel (optional)"]
    end

    subgraph L6["Model and Data Layer"]
        MQL["Simulation engine<br/>HSPICE (default)<br/>ASM-HEMT level=81"]
        DATA["Official .pms data<br/>IV / IG / CV / S"]
    end

    subgraph L7["Knowledge Layer"]
        KB["Parameter knowledge base<br/>Ranges · Grouping · Coupling groups · Equations"]
        CFG["Run configuration<br/>Thresholds · Budgets · Domain order"]
    end

    CLI --> G
    WEB --> G
    G --> LLM
    LLM --> TOOLS
    G --> J & JG & PS & CV & PROBE & GATE
    J & JG & PS & CV & PROBE --> BE
    G --> SSH
    BE --> MQL
    SSH --> MQL
    MQL --> DATA
    KB --> LLM
    KB --> J
    CFG --> G
```

**Layer responsibilities**

| Layer | Responsibility | Does not do |
|---|---|---|
| Interaction layer | Start/stop, live logs, status viewing, manual control | Does not participate in parameter decisions |
| Orchestration layer | Node scheduling, conditional routing, state and persistence | Does not perform numerical optimization |
| Intelligence layer | Define features, targets, guardrails, stage order, and mechanism hypotheses | Does not directly modify model parameters |
| Numerical layer | Search, parameter selection, joint grids, guardrail evaluation | Does not interpret physical semantics |
| Execution layer | Uniformly wraps simulation-engine calls and file transfer | Does not make business judgments |
| Model and data layer | Simulation, model cards, official data | Does not expose internal details to upper layers |
| Knowledge layer | Parameter ranges, grouping, coupling relationships, equation summaries | Does not hard-code data-dependent magnitudes |

---

## 3. Control Flow

```mermaid
flowchart TD
    START([START]) --> PREPARE[prepare<br/>Project and model source preparation]
    PREPARE --> AUDIT[audit<br/>Data profiling]
    AUDIT --> PLAN[plan<br/>LLM planning]
    PLAN --> HEALTH[health<br/>Baseline · Switches · Trustworthiness]
    HEALTH -- "trusted = true" --> INIT[init<br/>Initial value identification]
    HEALTH -- "trusted = false" --> END([END])

    INIT --> FIT[fit<br/>Within-stage search]
    FIT -- "Converged" --> QA[qa<br/>Official report]
    FIT --> CHECK[check<br/>Per-page error · Features · Guardrails]
    CHECK --> DECIDE[decide<br/>LLM decision + rule fallback]

    DECIDE -- "continue / switch_group" --> FIT
    DECIDE -- "reinit" --> INIT
    DECIDE -- "finish" --> QA
    DECIDE -- "end" --> END

    QA -- "Passed" --> SAVE[save<br/>Deliver model card and parameters]
    QA -- "Not passed and within budget" --> FIT
    QA -- "Retries exhausted / refine complete" --> SAVE
    SAVE --> END
```

**Node responsibilities**

| Node | Responsibility | Key outputs |
|---|---|---|
| `prepare` | Create isolated project, rebuild model source, register data sources, sync device geometry, build view filters | Project context, data sources, geometry information |
| `audit` | Read-only data: group/axis/page/vector layout, curves, S-parameter facts | Data profile, data curves |
| `plan` | LLM defines features from curves, feature-to-parameter mappings, stage table, objective function, guardrails, and switches | Planning object |
| `health` | Read effect switches, run baseline, verify "errors actually change after parameter modification" | Switches, baseline, trust flag |
| `init` | Infer initial values from data, empirically adjudicate multiple candidates, no full-space scan | Parameter initial values |
| `fit` | Compute J within current stage, select parameters, joint grid, bounded coordinate search, read-back verification | Parameters, objective values, selected parameters |
| `check` | Re-simulate and compute per-page error, features, hard/soft guardrails, domain error, and page-level diagnostics | Errors, per-page results, feature values |
| `decide` | Based on numerical values and diagnostics, decide continue/switch group/rollback/reinit/mechanism test/wrap-up | Next action and decision record |
| `qa` | Invoke official QA, poll, export and parse report | QA conclusion, official normalized RMSE |
| `save` | Roll back to historical best if necessary, copy model card, write parameter snapshot | `.lib`, parameters `.json` |

> `decide` action space: `continue`, `switch_group`, `rollback`, `reinit`, `mechanism` (mechanism test), `custom_stage` (temporary joint stage), `revise_stage_order` (stage table revision), `finish`, `end`. All actions are constrained by budgets and hard guardrails.

---

## 4. Domains and Stages: Large Loop Nested with Small Loop

```mermaid
flowchart TB
    subgraph DOMAIN["Large loop (domain level)"]
        direction LR
        IV["IV<br/>DC output/transfer"] --> IG["IG<br/>Gate leakage"]
        IG --> CV["CV<br/>Capacitance-voltage"]
        CV --> S["S<br/>Small-signal"]
    end

    subgraph STAGE["Small loop (stage level, within each domain)"]
        direction LR
        EF["fit<br/>Search"] --> EC["check<br/>Evaluate"]
        EC --> ED["decide<br/>Decide"]
        ED -- "Continue / Switch group" --> EF
    end

    subgraph INNER["Search inner loop (within a single stage)"]
        direction LR
        SEL["J parameter selection<br/>Sensitivity + reachability"] --> JOINT["Joint small grid<br/>Strongly coupled pairs"]
        JOINT --> STEP["Bounded coordinate step<br/>±step size / halving"]
        STEP --> EVAL["Candidate evaluation<br/>Error + features + guardrails"]
        EVAL -- "Not converged" --> SEL
    end

    DOMAIN --> STAGE --> INNER
```

**Cross-domain parameter extraction ABCD**

| Stage | Behavior |
|---|---|
| **A. IV initial model** | Search based only on IV domain error; CV/IG do not yield to IV |
| **B. CV / IG initial model** | Snapshot other domain baselines when entering new domain; search based only on this domain's error |
| **C. Cross-validation** | Perform per-domain sensitivity on shared parameters when switching domains (C1); 3×3 grid on dual-domain-sensitive known coupling pairs (C2) |
| **D. Full-domain fine-tuning** | After stage table completes, perform small-step joint fine-tuning on high-utility parameters using full-domain error |

**Guardrail system**

| Guardrail | Role |
|---|---|
| Page-level guardrail | Single-page error worsens beyond limit relative to domain baseline → record violation, hand to `decide` |
| Page-level gate | Before delivery/entering QA, all page errors must be below configured thresholds |
| Domain-level gate | Domain switch allowed only after all stages of current domain are visited and error is not above entry baseline |
| Domain lock | Refuse to jump to another incomplete domain while current domain is incomplete; preserve S-domain path to revisit IV/CV |
| Cross-domain guardrail | Periodic full-domain validation during S-parameter stages; IV/CV regression over limit → forced rollback, prohibit sacrificing old domains |
| Hard feature guardrail | Thresholds, SS, capacitance ratios, etc. out of bounds → candidate directly rejected, even if total error is lower |

---

## 5. Single-Round Search Inner Loop

```mermaid
flowchart LR
    A["Read current parameters"] --> B["set_param<br/>Send only changed items"]
    B --> C["Simulate / refresh views"]
    C --> D["Export observation vector<br/>Data-side fixed-scale normalization"]
    D --> E["Compute error + features + guardrails"]
    E --> F{"Accept?"}
    F -- "Improved and guardrails pass" --> G["Update best / snapshot"]
    F -- "No improvement or guardrail rejected" --> H["Revert step / halve step size"]
    G --> I["Move to next candidate"]
    H --> I
```

Design highlights:

- **Send parameters only for changed items**, reducing round trips per evaluation;
- **J normalization scale uses data-side fixed RMS**, avoiding J inflation when the model side approaches zero;
- **J is used only for parameter selection and reachability judgment, not to decide search direction**; direction is determined by measured error, avoiding misleading local slopes in strongly nonlinear regions (subthreshold exponential region, high-field collapse region);
- **Candidates must pass hard guardrails**, preventing degraded parameters from being traded for lower total error;
- **Refresh views by observation domain before evaluation**, ensuring differences use simulation results under the new parameters.

---

## 6. Data Flow and Persistence

```mermaid
flowchart LR
    PMS["Official .pms data<br/>IV / IG / CV / S"] --> AUDIT["audit<br/>Data facts"]
    AUDIT --> PLAN["plan<br/>LLM planning"]
    KB["Parameter knowledge base<br/>Ranges / Grouping / Coupling / Equations"] --> PLAN
    PLAN --> PROJ["Simulation session<br/>Model/data source"]
    PROJ --> CHECK["check<br/>Model curves + Error"]
    CHECK --> DECIDE["decide<br/>Decision"]
    DECIDE --> PROJ
    CHECK --> SAVE["save<br/>Deliver"]
    SAVE --> LIB["Model card .lib"]
    SAVE --> JSON["Parameter snapshot .json"]
    CHECK --> LIVE["Live status<br/>Written each round"]
    LIVE --> WEBUI["Web console"]
    LIVE --> RESUME["Checkpoint recovery<br/>Parameter checkpoint / Full state"]
    LIVE --> QA["qa<br/>Official report"]
    QA --> XLSX["QA report"]
```

| Run artifact | Purpose |
|---|---|
| `agent_*_<project>.lib` | Final model card, directly usable for simulation |
| `agent_*_<project>_params.json` | Parameters, per-page error, features, switches, QA info |
| `_live_<project>.json` | Per-round live status, for console and checkpoint recovery |
| `_state_<project>.json` | Full state, for full checkpoint recovery |
| `qa_<project>.xlsx` | Official QA report (when export succeeds) |

> Run artifacts and logs are local runtime files and are not distributed with the submission package.

---

## 7. Deployment Topology

```mermaid
flowchart TB
    subgraph AGENT["Agent host"]
        UI["Command line / Web console"]
        ORCH["LangGraph orchestration + Numerical search"]
        FS["Local snapshots and checkpoints"]
        UI --> ORCH
        ORCH --> FS
    end

    subgraph MODEL["Modeling host"]
        MCP["Simulation service (optional)"]
        MQL["Simulation engine + ASM-HEMT<br/>HSPICE (default)"]
        MCP --> MQL
    end

    LLM["LLM service<br/>Anthropic Messages compatible endpoint"]
    DATA["Official data and model cards"]

    ORCH -- "MCP over SSE" --> MCP
    ORCH -- "SSH / SCP" --> DATA
    DATA --> MQL
    ORCH -- "HTTPS" --> LLM
```

**Configuration principles**

- Host addresses, SSH targets, key paths, LLM endpoints, and credentials are injected via environment variables; no real values are stored in the package;
- Only one modeling instance is used per run, avoiding multiple agents competing for the same simulation host;
- Project names include timestamps by default, ensuring isolation between runs.

---

## 8. Key Mechanisms

### 8.1 Data-Driven Planning

`audit` outputs only data facts without precomputing shape metrics; `plan` has the LLM define features from curves, feature-to-parameter mappings, stage order, objective functions, and guardrails. Code performs evaluability checks and fallbacks on LLM output, preventing non-executable plans from entering search.

### 8.2 Bounded Pattern Search

Does not invoke the modeling tool's generic optimizer; the Agent drives candidate points itself: for each parameter, first try positive/negative step; if no improvement, halve the step; if outside the initial window with no improvement, expand the window; candidates rejected by hard guardrails are discarded. Supports multi-start and joint grids within stages.

### 8.3 Role of J (Jacobian Matrix)

`J = ∂y/∂p` is computed via relative perturbation and central differences, normalized by data-side fixed scale. Column norms of J measure sensitivity, reachable range measures how close parameters are to bounds, `Jᵀr` serves only as local reference. J is used for **parameter selection**, not for deciding search direction.

### 8.4 Coupling Group Screening and Joint Grid

Before entering search, bounded screening is performed on coupling groups declared in the knowledge base: only groups with measured responses enter joint search; invalid groups are skipped. Strongly coupled parameter pairs use a 3×3 small grid for joint optimization, with directions either positive or negative, and a cap on grid points.

### 8.5 Mechanism Tests

When the parameter mapping table cannot explain the data, the LLM may propose physical hypotheses of "switch + companion parameter initial values". Code first probes whether companion parameters improve error before deciding to apply; failed tests roll back to the pre-test snapshot. Mechanism tests have global opening-count and per-test exploration-round budgets.

### 8.6 QA-Driven Delivery

`qa` invokes the official QA workflow and parses the report to obtain official normalized RMSE. If not passed, returns to `fit` within budget for another squeeze round; if retries are exhausted or full-domain fine-tuning is complete, delivers current best to avoid spinning.

### 8.7 Checkpoint Recovery and Manual Control

Live status is written every round, supporting two recovery modes: parameter checkpoint (with device fingerprint verification to prevent cross-device misuse) and full state checkpoint. The console provides two manual commands: pause (at safe point) and "stop and deliver best"; commands are one-shot and time-limited.

---

## 9. Deliverables and Configuration

| Category | Content |
|---|---|
| Model artifacts | Final model card `.lib`, parameter snapshot `.json` |
| Quality evidence | Official QA report `.xlsx`, per-page error, feature evaluation |
| Runtime capabilities | Web console, checkpoint recovery, watchdog scripts, instance occupancy detection |
| Scaling capabilities | Merged parameters, per-source acceptance table, per-page results, run archive (optional submodule) |
| Configuration | `config.json`: search rounds, step size, convergence line, joint grid, domain order, guardrail ratios, QA retry budget |
| Knowledge | Parameter catalog, parameter families, coupling groups, equation summaries |

All thresholds are adjustable in `config.json` without code changes; missing items use code defaults.

---

## 10. Multi-Size × Multi-Temperature Submodule

### 10.1 Purpose and Boundaries

The four-domain workflow solves parameter extraction for a **single device**. Multi-size, multi-temperature data describe **a set of devices under the same process**: they share one model card, but differ in geometry (W/L/nf) and temperature.

The scaling submodule is an **independent post-processing module**:

- **Input**: main workflow checkpoint (parameters, switches, delivery card) + scaling configuration + multiple `.pms` sources;
- **No re-planning**: does not call LLM, does not redefine features and guardrails; parameters are inherited from the main workflow checkpoint;
- **Frozen list protects parameters already determined by the main workflow**; stage table determines actual search items, avoiding skewing converged single-point results;
- **Independently optional**: entry point and configuration are independent of the main workflow; when disabled by default (`enabled=false`), it does not run.

### 10.2 Submodule Architecture

```mermaid
flowchart LR
    subgraph UP["Upstream input"]
        FIVE["Main workflow checkpoint<br/>Parameters · Switches · Delivery card"]
        CFG["Scaling configuration<br/>Source list · Weights · Stage table · Frozen items"]
    end

    subgraph SCALE["Scaling submodule"]
        INHERIT["Parameter inheritance<br/>+ Freeze protection"]
        REG["Multi-source registration<br/>Upload · load_data · filter"]
        TEMP["Temperature grouping<br/>Set temperature per source"]
        MEAS["Per-source measurement<br/>Page error @T"]
        WEIGHT["Weighted aggregation<br/>By source weight"]
        SEARCH["Stage coordinate search<br/>±step size · Multiple rounds"]
    end

    subgraph OUT["Output"]
        MERGE["Merged parameters"]
        ACCEPT["Per-source acceptance table"]
        ARCHIVE["Run archive<br/>params / per_page"]
    end

    FIVE --> INHERIT
    CFG --> INHERIT
    INHERIT --> REG --> TEMP --> MEAS --> WEIGHT --> SEARCH
    SEARCH -- "Next round / Next stage" --> TEMP
    SEARCH --> MERGE --> ACCEPT --> ARCHIVE
```

### 10.3 Processing Flow

```mermaid
flowchart TD
    A["Read main workflow checkpoint<br/>Parameters / Switches / final_card"] --> B["Read scaling configuration"]
    B --> C{"enabled?"}
    C -- "No" --> Z["Skip, do not change main workflow"]
    C -- "Yes" --> D["Load model card<br/>Register model source"]
    D --> E["Write frozen parameters<br/>Protect items determined by main workflow"]
    E --> F["Upload and register multiple .pms sources"]
    F --> G["Group by temperature"]
    G --> H["Per-source per-page measurement<br/>Key = source:page@temperature"]
    H --> I["Aggregate error by source weight<br/>Preserve per-source errors"]
    I --> J["Stage table coordinate search<br/>Multiple rounds ±step size per stage"]
    J --> K{"Stage table complete?"}
    K -- "No" --> G
    K -- "Yes" --> L["Take global best point"]
    L --> M["Per-source acceptance<br/>Output parameters and per-page results"]
```

**Key design**

| Design | Role |
|---|---|
| Parameter inheritance + freezing | Reuse converged thresholds, mobility, capacitance, gate leakage parameters from main workflow; search only size/temperature-sensitive items |
| Multi-source registration | Each source independently uploaded, registered, filter-built; page key includes source name to prevent cross-device overwrite |
| Temperature grouping | Set global temperature variable once per temperature, measure per source within group, reducing redundant simulation |
| Source weights | Main group and key variation group can be weighted; equal weights by default; total error is weighted average, with per-source errors also output |
| Stage coordinate search | Reuse main Agent's knowledge base boundaries, zero-value scales, objective function, and parameter clipping; no second search logic introduced |
| Per-source acceptance | Not only total error, but each source's size, temperature, and error, preventing total error from masking individual device failure |

### 10.4 Parameter Layering and Search Order

Size and temperature affect model parameters differently; the stage table is organized in the following order:

| Category | Typical parameters | Multi-device behavior | Search order |
|---|---|---|---|
| **W / nf pure multiplicative** | `u0` / `voff` / `vsat` / `rsc` / `rdc` / capacitance parameters | Width and exponent only multiply into current and charge; fitted parameters need not change | Usually frozen |
| **access region** | `ns0acc*` / `u0acc*` / `mexpacc*` | Independent of W, determines access resistance and current | Mid-stage |
| **Short-channel (L-related)** | `eta0` / `vdscale` / `lambda` / `cdscd` | Mainly affects devices whose L deviates from baseline | Mid-to-late stages |
| **Thermal (absolute quantities)** | `rth0` / `cth0` / `ute` / `at` / `kt1` | Thermal resistance is an absolute per-instance quantity; multiple sizes share the same value | Last, accept compromise |

> W/nf is pure multiplicative scaling: changing size only multiplies by a factor, unit-normalized parameters need not be re-extracted. What truly requires multi-size data for identification is short-channel parameters; thermal resistance is an absolute quantity, and multiple sizes sharing the same parameter necessarily involve structural compromise.

### 10.5 Configuration and Output

| Configuration item | Meaning |
|---|---|
| `enabled` | Whether to enable the scaling submodule, default off |
| `model_card` | Model card path; when empty, inherits delivery card from main workflow checkpoint |
| `sources` | Multiple data sources: name, path, domain; W/L/nf/T parsed from data headers |
| `source_weights` | Weighted by source; sources not listed default to weight 1.0 |
| `freeze` | Frozen parameter list, unchanged during search |
| `stage_order` | Scaling stage table: each stage is a group of size/temperature-sensitive parameters |
| `rounds` | Coordinate search rounds per stage |
| `domains` | Data domains used for measurement, default IV |

| Output | Content |
|---|---|
| Merged parameters | Final parameters shared across multiple devices |
| Per-source acceptance table | Source name, W/L/nf/T, that source's error |
| Per-page results | `source:page@temperature → error` |
| Run archive | `params.json`, `per_page.json`, for review and continuation |

### 10.6 Relationship with Main Workflow

```
Four-domain single-point extraction ──> Delivery card + Full checkpoint ──> Scaling submodule (optional) ──> Merged card + Per-source acceptance
```

The scaling submodule does not change the graph structure of the four-domain workflow, nor does it affect single-device delivery; it is enabled only when a multi-size, multi-temperature merged card is needed. When enabled, it still reuses the main Agent's modeling interface, knowledge base boundaries, and objective function, ensuring consistent parameter semantics across the two workflows.

---

## 11. Design Principles

1. **Separate facts from interpretation**: `audit` outputs only facts, LLM only interprets and plans, numerical layer only executes.
2. **Hard constraints take precedence over scores**: candidates violating guardrails are rejected even if total error is lower.
3. **Determine domains first, then stages, then scan parameters**: domain gates and domain locks guarantee order and prevent LLM domain-skipping from disrupting it.
4. **Derive magnitudes from data**: initial values, step sizes, J scales, zero-value parameter scales are all derived from data, not hard-coded.
5. **Rollback-capable**: mechanism tests, cross-domain revisits, QA retries all have budgets and snapshots, allowing return to historical best on failure.
6. **Verifiable**: every decision leaves observations, actions, results, and judgments for human review.
