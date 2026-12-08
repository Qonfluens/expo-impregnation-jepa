# How the models work

One diagram per component. Solid boxes are computed; rounded boxes are data. Results are in [RESULTS.md](RESULTS.md).

## 0. Overview

```mermaid
flowchart LR
    SIM["Simulator<br/>generate.py"] --> IN(["Inputs available in the field<br/>patches, buffers, chemistry, sex"])
    SIM --> TGT(["Simulated tracks<br/>target view of the JEPA, training only"])
    SIM --> Y(["Hair concentration<br/>censored at the LOD"])
    IN --> MIND["MIND GLM"]
    IN --> JEPA["JEPA + head"]
    TGT --> JEPA
    IN --> CNN["Supervised CNN"]
    Y --> MIND
    Y --> JEPA
    Y --> CNN
    MIND --> EV["Block CV<br/>held-out block, true log concentration"]
    JEPA --> EV
    CNN --> EV
```

## 1. Simulator (truth and observation)

```mermaid
flowchart TB
    subgraph TRUTH["Truth"]
        L["Landscape at 1 m<br/>parcels, crops, organic share, hedges, roads"] --> N["Nests<br/>habitat suitability"]
        SUB["Synthetic substances<br/>logKow, logKoa, DT50, crop x substance calendar"] --> DEP
        FARM["Optional: farms and municipalities<br/>farm-specific use, dose, dates"] --> DEP
        L --> DEP["Deposit field<br/>drift footprint x load(t) + background"]
        SP["Optional: species of each individual<br/>factors on range, intake, ke, khair"] --> MOV
        SP --> PBK
        N --> MOV["Nightly movement<br/>simplified MULOT, 10-min steps"]
        L --> MOV
        MOV --> EXP["External exposure along the track"]
        DEP --> EXP
        EXP --> PBK["PBK: gut -> central -> hair<br/>individual ke, khair"]
        PBK --> H["Hair concentration at day 30"]
    end
    subgraph OBS["Observation"]
        H --> MEAS["Analytical noise<br/>LOD censoring"]
        DEP --> MAP["Analyst maps<br/>ppp_obs: all substances, bias + noise<br/>ppp_sub_obs: own substance, optionally degraded or downscaled from sales"]
        MAP --> PATCH(["Patch 128 x 128 m<br/>+ optional 512 m coarse patch"])
        MAP --> BUF(["Buffers 20 / 100 / 500 m"])
        MOV --> TRAJ(["Hourly tracks<br/>position, habitat, hedge, activity,<br/>deposit (true or read from the analyst map),<br/>internal concentrations"])
    end
```

## 2. MIND GLM (reference model)

```mermaid
flowchart LR
    NEST(["Nest position"]) --> B["Disc buffers 20, 100, 500 m"]
    B --> C["12 covariates<br/>habitat area, hedge length,<br/>mean observed deposit, organic ratio"]
    C --> LOG["log1p, standardised<br/>on the labelled subset"]
    CH(["Chemistry + sex"]) --> X
    LOG --> X["Design matrix X"]
    X --> GLM["Censored Bayesian GLM (Stan)<br/>y ~ Normal(alpha + X beta, sigma)<br/>censored: P(y < log LOD)"]
    GLM --> P(["Posterior predictive<br/>mean, 90 % interval, lpd"])
```

**MIND + substance buffers** adds the three `ppp_sub_mean_r` covariates (mean of the individual's own substance map in each disc) to X.

## 3. JEPA: self-supervised pre-training, then a head

Pre-training uses no label: the context encoder learns to predict, from what is available in the field, the embedding of the simulated track.

```mermaid
flowchart LR
    subgraph CONTEXT["Context (available in the field)"]
        P(["Patch C x 128 x 128<br/>C = 6, or 7 with the substance channel"]) --> CNN1["3 x Conv2d stride 2<br/>+ BatchNorm + ReLU, global pool"]
        PC(["Optional coarse patch 512 m"]) -.-> CNN2["Same CNN, own weights"]
        T(["Chemistry + sex"]) --> MLP1["MLP -> 16"]
        CNN1 --> HEAD["MLP -> s_x (d = 8)"]
        CNN2 -.-> HEAD
        MLP1 --> HEAD
        HEAD --> PRED["Predictor P_phi<br/>MLP d -> 32 -> d"]
        PRED --> SHAT(["s_hat"])
    end
    subgraph TARGET["Target (simulated track, training only)"]
        Y(["Hourly track, 30 days<br/>honest view: no internal concentrations"]) --> TE["Target encoder E_y<br/>Conv1d per day -> pool -> MLP"]
        TE --> SY(["s_y online"])
        Y --> EMA["EMA copy of E_y<br/>(momentum 0.99)"]
        EMA --> SE(["s_y EMA"])
    end
    SHAT --> LOSS["Loss = 25 x [MSE(s_hat, s_y EMA) + MSE(s_y, s_hat)]<br/>+ VICReg variance and covariance terms<br/>on s_hat and s_y (anti-collapse)"]
    SE --> LOSS
    SY --> LOSS
```

After pre-training the encoder is frozen and `s_hat` becomes a set of 8 covariates:

```mermaid
flowchart LR
    S(["Frozen s_hat<br/>one per seed"]) --> SEL{"Which seeds?"}
    SEL -->|"rule fixed in advance:<br/>largest effective rank on the<br/>validation block, no label"| ONE["Selected seed"]
    SEL -->|"all seeds"| ENS["Ensemble:<br/>mean of the per-seed predictions"]
    SEL -->|"all seeds"| CAT["Concatenation:<br/>6 x 8 covariates"]
    ONE --> HD{"Head on N labels<br/>+ chemistry + sex"}
    ENS --> HD
    CAT --> HD
    HD -->|"few labels"| LIN["Censored GLM (Stan)<br/>or Tobit MAP"]
    HD -->|"many labels"| NL["Tobit MLP<br/>16 hidden units, early stopping"]
```

**Crop-resolved target and per-substance slopes** (RESULTS section 15). Variant `crops`: the target view also holds `crop_fp_<crop>`, the drift footprint of each crop along the track (substance-blind). Head `inter`: the frozen features × [1, one-hot substance], i.e. one slope per substance and feature, shrunk towards the common slope. Fine-tuning (`--finetune`): the selected seed's context encoder initialises the supervised CNN below. The same head as a full Bayesian model, with the shrinkage tau estimated per latent dimension: `stan/glm_censored_hier.stan`, `fit_stan_hier.R` (RESULTS section 16).

```mermaid
flowchart LR
    TR(["Track: position, habitat, hedge, activity,<br/>deposit from the analyst map"]) --> TV["Target view"]
    CF(["Footprint of each crop along the track<br/>(crop register, substance-blind)"]) -->|"variant crops"| TV
    TV --> JE["JEPA pre-training"]
    JE --> SH(["Frozen s_hat"])
    SH --> IH["inter head: s_hat x one-hot substance<br/>slopes shrunk to a common slope"]
    SUB(["Substance of the individual"]) --> IH
    JE -.->|"--finetune"| FT["Supervised CNN initialised<br/>from the context encoder"]
```

## 4. Supervised CNN (Tobit)

Same context encoder as the JEPA, trained end to end on the labels only.

```mermaid
flowchart LR
    P(["Patch C x 128 x 128"]) --> E["Context encoder<br/>(same architecture as the JEPA)"]
    T(["Chemistry + sex"]) --> E
    E --> L["Linear head -> mu<br/>+ learned sigma"]
    L --> TOB["Tobit loss<br/>observed: Normal density<br/>censored: Normal CDF at log LOD"]
    LAB(["N labels:<br/>80 % fit, 20 % early stopping"]) --> TOB
```

## 5. Oracles (ceilings, not models)

```mermaid
flowchart LR
    EXT(["True mean external exposure"]) --> G["Censored GLM"]
    TK(["True ke, khair"]) -.->|"oracle exposure + TK"| G
    CH(["Chemistry + sex"]) --> G
    G --> R(["What a perfect exposure covariate would explain"])
```

## 6. From sales records to parcel loads (downscaling, `impregnation/farms.py`)

```mermaid
flowchart TB
    subgraph TRUTH["Truth (simulated)"]
        F["Farms: seat in a municipality,<br/>parcels drawn around the seat<br/>(some in neighbouring municipalities)"] --> PR["Farm practice per crop x substance:<br/>used or not, dose factor, date shift"]
        PR --> LD["True load per parcel and time"]
    end
    PR --> SALES(["Sales per buyer municipality<br/>x substance (one year)"])
    RPG(["Crop type of every parcel<br/>(farm unknown)"]) --> W
    AUTH(["Authorised uses crop x substance,<br/>applications per season"]) --> W
    SALES --> W
    subgraph DOWN["Downscaling (analyst), repeated for each ensemble member"]
        PRIOR["Draw kernel range ~ log-uniform 200-3000 m<br/>and use share u[crop, substance] ~ Beta(2, 2)"] --> W["Weight of parcel p for municipality c:<br/>area x authorised x applications x u<br/>x exp(-distance(p, c) / range)"]
        W --> MC["Mass conservation per municipality:<br/>sales spread in proportion to the weights"]
        MC --> TP["Load per area x time profile<br/>of one application at an unknown date"]
    end
    TP --> ENSM(["Ensemble of parcel loads:<br/>mean -> substance channel and buffers<br/>(spread available)"])
```

## 7. Two-encoder model (`learn/two_encoders.py`)

No PBK step and no simulated track: an input encoder of the landscape and an encoder of the measured hair panel share a latent space; a decoder conditioned on the substance's chemistry predicts the hair concentration of any substance, including one never seen in training.

```mermaid
flowchart LR
    subgraph IN["Input encoder (available in the field)"]
        P(["Patch: habitat, hedges, roads,<br/>drift footprint of each crop<br/>(substance-blind)"]) --> C["CNN"]
        SX(["Sex, species one-hot"]) --> EI
        C --> EI["MLP -> z_in"]
    end
    subgraph SUBST["Substance token"]
        CH(["logKow, logKoa, log DT50"]) --> ES["MLP -> e_s"]
    end
    subgraph OUT["Hair encoder (training only)"]
        Y(["Measured panel: one value per substance,<br/>censored flag, some entries masked"]) --> PHI["Per-entry MLP of (y_s, censored, e_s)"]
        PHI --> POOL["Mean over visible entries"]
        POOL --> RHO["MLP -> z_out"]
    end
    ES --> PHI
    EI --> DEC["Decoder Dec(z, e_s):<br/>MLP on [z, e_s, z x W e_s]<br/>-> mu_s, sigma_s"]
    RHO --> DEC
    ES --> DEC
    DEC --> L["Tobit loss on the panel<br/>from z_in (prediction) and z_out (reconstruction)<br/>+ align z_in to z_out + variance term"]
    EI -.->|"agreement"| RHO
```

At test time only the input encoder, the substance token and the decoder are used. Ablation: the same input encoder and decoder trained on the prediction loss only ("multi-output CNN"). With several species, the species is a one-hot input of the input encoder; `--no-species` hides it, and `--cross-species` trains on one species only (no species input) and predicts the other.

## 8. Evaluation protocol: leave-one-block-out CV

```mermaid
flowchart LR
    B(["8 spatial blocks<br/>(independent landscapes)"]) --> K["Fold k"]
    K --> TE["Test: block k"]
    K --> VA["Validation: block k+1<br/>JEPA diagnostics only, no label"]
    K --> TR["Training pool: 6 other blocks"]
    TR --> PT["JEPA pre-training<br/>on the whole pool, no label"]
    TR --> LS["Nested label subsets<br/>N = 50, 100, 200, 400, 800, all<br/>shared by every model"]
    LS --> FIT["Fit heads, GLMs and CNN"]
    PT --> FIT
    FIT --> SC["Scores on block k against the true<br/>log concentration: within-substance Spearman,<br/>RMSE, 90 % coverage, lpd"]
```
