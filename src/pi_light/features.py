"""Pi Light: features. Refactored from the supplied notebooks."""

from .config import lru_cache, np, re
from . import config as _cfg

# Mục 4 – Frozen PI v3.1 (40D)
# Thay đúng PI Numeric v2 30D của notebook gốc.

MAX_CHAR_DIST=90
NEGATION_LOOKBACK=45

BEAT_EXPECTATION_PATTERNS=[
    "beat expectations","beats expectations","beating expectations",
    "above expectations","better than expected","stronger than expected",
    "exceeded expectations","exceeds expectations"
]
MISS_EXPECTATION_PATTERNS=[
    "missed expectations","misses expectations","below expectations",
    "worse than expected","weaker than expected","lower than expected",
    "cut guidance","cuts guidance","lowered guidance","downgraded guidance",
    "cut forecast","cuts forecast","lowered forecast"
]

def _lexicon_regex(terms):
    alts=sorted({t.lower() for t in terms},key=lambda x:(-len(x),x))
    return re.compile(r"(?<!\w)(?:"+"|".join(map(re.escape,alts))+r")(?!\w)",re.IGNORECASE)

NEGATION_PREFIX_RE=re.compile(
    r"(?:"
    r"\bnot(?:\s+(?:expected|likely|projected|forecast|forecasted|set|supposed))?(?:\s+to)?|"
    r"\b(?:do|does|did)\s+not|"
    r"\b(?:don['’]t|doesn['’]t|didn['’]t|can['’]t|cannot)|"
    r"\b(?:fail|fails|failed)\s+to|"
    r"\b(?:no|never|without|hardly|barely)"
    r")(?:\s+\w+ly)?\s*$",
    re.IGNORECASE
)
CLAUSE_BOUNDARY_RE=re.compile(
    r"[.;!?]|\b(?:but|while|whereas|although|though|however|yet|despite)\b",
    re.IGNORECASE
)

def _find_mentions(text,regex,group_map):
    out=[]
    for m in regex.finditer(text):
        term=m.group(0).lower()
        out.append({"term":term,"start":m.start(),"end":m.end(),"group":group_map[term]})
    return out

def _is_negated(text,mention):
    left=text[max(0,mention["start"]-NEGATION_LOOKBACK):mention["start"]]
    boundary=list(CLAUSE_BOUNDARY_RE.finditer(left))
    if boundary:
        left=left[boundary[-1].end():]
    return bool(NEGATION_PREFIX_RE.search(left))

def _gap(a,b):
    if a["end"]<=b["start"]:
        return b["start"]-a["end"]
    if b["end"]<=a["start"]:
        return a["start"]-b["end"]
    return -1

def _crosses_clause_boundary(text,a,b):
    lo,hi=sorted((a["end"],b["start"])) if a["start"]<=b["start"] else sorted((b["end"],a["start"]))
    if hi<=lo:
        return False
    return bool(CLAUSE_BOUNDARY_RE.search(text[lo:hi]))

def _nearest_valid_direction(text,indicator,directions):
    candidates=[]
    for d in directions:
        gap=_gap(indicator,d)
        if gap<0 or gap>MAX_CHAR_DIST:
            continue
        if _crosses_clause_boundary(text,indicator,d):
            continue
        after_penalty=0 if d["start"]>=indicator["end"] else 1
        candidates.append((gap,after_penalty,d["start"],d))
    return min(candidates,key=lambda x:x[:3])[-1] if candidates else None

def _contains(text,patterns):
    return any(p in text for p in patterns)

def _scaled_count(x,cap):
    return min(float(x),float(cap))/float(cap)

ONTOLOGY_V3={
    "fundamental":[
        "revenue","revenues","sales","turnover","income","net income","profit","profits",
        "earnings","eps","earning per share","earnings per share","ebit","ebitda",
        "operating profit","operating income","gross profit","margin","margins","gross margin",
        "operating margin","profit margin","cash flow","free cash flow","loss","losses",
        "cost","costs","expense","expenses","operating cost","operating costs","opex","capex",
        "same-store sales","comparable sales","comp sales","return on equity","return on assets","roe","roa"
    ],
    "financial_position":[
        "debt","net debt","liability","liabilities","cash","cash balance","cash position",
        "liquidity","leverage","inventory","inventories","asset","assets","working capital",
        "book value","equity","borrowings","credit facility","balance sheet"
    ],
    "expectation":[
        "guidance","forecast","forecasts","outlook","estimate","estimates","consensus",
        "expectation","expectations","projection","projections","earnings guidance",
        "revenue guidance","sales guidance","profit guidance"
    ],
    "operational":[
        "demand","order","orders","order intake","order book","backlog","booking","bookings",
        "capacity","production","output","productivity","efficiency","utilization","plant utilization",
        "shipment","shipments","delivery","deliveries","customer","customers","subscriber","subscribers",
        "user growth","headcount","workforce","employee","employees","hiring","recruitment",
        "layoff","layoffs","job cuts","store","stores","new store","new stores","contract","contracts",
        "new contract","new contracts","pipeline","market share"
    ],
    "market":[
        "share price","stock price","shares","stock","market value","market cap","market capitalization",
        "valuation","trading volume","volume","yield","52-week high","52-week low",
        "all-time high","all-time low","index","benchmark"
    ],
    "analyst":[
        "rating","ratings","recommendation","recommendations","price target","target price","pt",
        "analyst","analysts","buy rating","sell rating","hold rating"
    ],
    "corporate_action":[
        "acquisition","acquisitions","acquire","acquires","acquired","merger","mergers",
        "takeover","takeovers","bid","bids","buyout","buyouts","buyback","buybacks",
        "repurchase","repurchases","share repurchase","share buyback","dividend","dividends",
        "special dividend","stock split","share split","spinoff","spin-off","spin off",
        "divestiture","divestment","offering","share offering","stock offering","secondary offering",
        "ipo","initial public offering","listing","delisting","partnership","partnerships",
        "joint venture","launch","launches","launched"
    ],
    "risk_regulatory":[
        "lawsuit","lawsuits","litigation","investigation","investigations","probe","probes",
        "regulator","regulatory","fine","fines","penalty","penalties","approval","approvals",
        "approved","rejection","rejected","recall","recalls","bankruptcy","bankrupt",
        "default","defaults","restructuring","fraud","fraudulent","warning","warnings",
        "compliance","antitrust","sec investigation","doj investigation","fda approval","fda"
    ],
    "macro":[
        "inflation","interest rate","interest rates","rate hike","rate cut","fed","federal reserve",
        "ecb","central bank","gdp","unemployment","jobs report","payrolls","oil","oil price",
        "crude","crude oil","gold","commodity","commodities","forex","fx","currency","currencies",
        "dollar","euro","yen","treasury","treasuries","bond yield","bond yields","recession",
        "economy","economic growth","tariff","tariffs"
    ],
}

V31_ADDITIONS={
    "fundamental":[
        "adjusted eps","diluted eps","basic eps","adjusted earnings","operating earnings",
        "core earnings","revenue growth","sales growth","earnings growth","profit growth",
        "organic growth","operating cash flow","funds from operations","ffo","gross sales","net sales"
    ],
    "financial_position":[
        "net cash","cash reserves","capital ratio","capital adequacy","tier 1 capital",
        "common equity tier 1","cet1","loan","loans","deposit","deposits","loan loss","loan losses",
        "credit loss","credit losses","loan-loss provision","loan loss provision","provision",
        "provisions","nonperforming loans","non-performing loans","npl"
    ],
    "expectation":[
        "analyst estimate","analyst estimates","street estimate","street estimates",
        "wall street estimate","wall street estimates","earnings estimate","earnings estimates",
        "eps estimate","eps estimates","revenue estimate","revenue estimates","sales estimate",
        "sales estimates","profit estimate","profit estimates","guidance range","forecast range"
    ],
    "operational":[
        "unit sales","units sold","traffic","foot traffic","same store sales",
        "comparable store sales","reservation","reservations","occupancy","load factor",
        "churn","retention","active users","monthly active users","daily active users","mau","dau"
    ],
    "market":[
        "trading price","closing price","opening price","market price","price movement","price move",
        "price gain","price loss","stock return","share return","total return","price performance",
        "market performance","52 week high","52 week low","record high","record low",
        "intraday high","intraday low","trading range","short interest","short position","short positions"
    ],
    "analyst":[
        "price objective","analyst target","broker target","brokerage","broker","research note",
        "coverage initiated","initiated coverage","rating action","analyst call"
    ],
    "corporate_action":[
        "capital raise","capital raising","funding round","equity financing","debt financing",
        "rights issue","private placement","share placement","tender offer","stake sale",
        "asset sale","strategic investment"
    ],
    "risk_regulatory":[
        "settlement","settlements","impairment","impairments","write-down","writedown",
        "write-off","writeoff","data breach","cyberattack","cyber attack","sanction","sanctions",
        "compliance issue","regulatory approval","regulatory rejection"
    ],
    "macro":[
        "exchange rate","exchange rates","fx rate","fx rates","currency rate","currency rates",
        "oil prices","crude prices","yield curve","credit spread","credit spreads","bond spread",
        "bond spreads","basis points","bps","jobless claims","consumer prices","cpi","ppi","pmi",
        "retail sales","trade balance"
    ],
}

UP_TERMS=[
    "edge up","edges up","edged up","inch up","inches up","inched up",
    "up","upward","upside","increase","increases","increased","increasing",
    "rise","rises","rose","rising","risen","grow","grows","grew","growing","growth",
    "improve","improves","improved","improving","improvement","gain","gains","gained","gaining",
    "surge","surges","surged","jump","jumps","jumped","climb","climbs","climbed",
    "boost","boosts","boosted","expand","expands","expanded","expanding",
    "raise","raises","raised","raising","rally","rallies","rallied","soar","soars","soared",
    "advance","advances","advanced","advancing","rebound","rebounds","rebounded",
    "recover","recovers","recovered","recovery","spike","spikes","spiked",
    "beat","beats","beating","exceed","exceeds","exceeded","above","higher",
    "strong","stronger","strength","better","robust","upgrade","upgrades","upgraded",
    "outperform","overweight"
]
DOWN_TERMS=[
    "edge down","edges down","edged down","inch down","inches down","inched down",
    "down","downward","downside","decrease","decreases","decreased","decreasing",
    "decline","declines","declined","declining","fall","falls","fell","falling","fallen",
    "drop","drops","dropped","dropping","reduce","reduces","reduced","reducing","reduction",
    "cut","cuts","cutting","slash","slashes","slashed","weaken","weakens","weakened",
    "weakening","weak","weakness","soft","softer","softness","slow","slows","slowed",
    "slowdown","lower","lowers","lowered","miss","misses","missed","below","worse",
    "downgrade","downgrades","downgraded","plunge","plunges","plunged",
    "tumble","tumbles","tumbled","slide","slides","slid","sliding",
    "slump","slumps","slumped","slumping","sink","sinks","sank","sinking",
    "dip","dips","dipped","dipping","slip","slips","slipped","slipping",
    "retreat","retreats","retreated","retreating","contracted","contracting","contraction",
    "shrink","shrinks","shrank","shrunk","shrinking","deteriorate","deteriorates",
    "deteriorated","deteriorating","selloff","sell-off","underperform","underweight"
]
STABLE_TERMS=[
    "little changed","no change","held steady","holds steady","remain flat","remains flat",
    "remained flat","flat","unchanged","stable","steady","maintained","maintains"
]
UNCERTAINTY_TERMS=[
    "uncertain","uncertainty","possibly","possible","potentially","potential","might","could",
    "risk","risks","risky","concern","concerns","concerned","warning","warnings",
    "volatile","volatility","unclear","doubt","doubts","likely","unlikely"
]

SPECIAL_EVENT_V31={
    "upgrade":("analyst","up"),"upgrades":("analyst","up"),"upgraded":("analyst","up"),
    "outperform":("analyst","up"),"overweight":("analyst","up"),
    "downgrade":("analyst","down"),"downgrades":("analyst","down"),
    "downgraded":("analyst","down"),"underperform":("analyst","down"),
    "underweight":("analyst","down"),
    "beat":("expectation","up"),"beats":("expectation","up"),"beating":("expectation","up"),
    "miss":("expectation","down"),"misses":("expectation","down"),"missed":("expectation","down"),
    "upside":("market","up"),"downside":("market","down"),
    "record high":("market","up"),"all-time high":("market","up"),
    "52-week high":("market","up"),"52 week high":("market","up"),
    "record low":("market","down"),"all-time low":("market","down"),
    "52-week low":("market","down"),"52 week low":("market","down"),
}

ONTOLOGY_CATEGORIES=list(ONTOLOGY_V3.keys())
ONTOLOGY_V31={
    category:list(dict.fromkeys(ONTOLOGY_V3[category]+V31_ADDITIONS.get(category,[])))
    for category in ONTOLOGY_CATEGORIES
}

def _build_unique_map(group_dict):
    out={}
    for group,terms in group_dict.items():
        for term in terms:
            term=term.lower()
            if term in out and out[term]!=group:
                raise ValueError(f"Duplicate ontology term: {term}: {out[term]} vs {group}")
            out[term]=group
    return out

ONTOLOGY_TERM_MAP=_build_unique_map(ONTOLOGY_V31)
ONTOLOGY_RE=_lexicon_regex(list(ONTOLOGY_TERM_MAP))

DIRECTION_MAP={t.lower():"up" for t in UP_TERMS}
DIRECTION_MAP.update({t.lower():"down" for t in DOWN_TERMS})
DIRECTION_MAP.update({t.lower():"stable" for t in STABLE_TERMS})
DIRECTION_RE=_lexicon_regex(list(DIRECTION_MAP))

UNCERTAINTY_MAP={t.lower():"uncertainty" for t in UNCERTAINTY_TERMS}
UNCERTAINTY_RE=_lexicon_regex(list(UNCERTAINTY_MAP))

SPECIAL_EVENT_RE=_lexicon_regex(list(SPECIAL_EVENT_V31))

MARKET_MOTION_TERMS={
    "rally","rallies","rallied","soar","soars","soared","surge","surges","surged",
    "jump","jumps","jumped","climb","climbs","climbed","gain","gains","gained",
    "advance","advances","advanced","advancing","rebound","rebounds","rebounded",
    "spike","spikes","spiked","plunge","plunges","plunged","tumble","tumbles","tumbled",
    "slide","slides","slid","sliding","slump","slumps","slumped","slumping",
    "sink","sinks","sank","sinking","dip","dips","dipped","dipping",
    "slip","slips","slipped","slipping","retreat","retreats","retreated","retreating",
    "selloff","sell-off"
}
MARKET_CONTEXT_RE=re.compile(
    r"(?:\$[A-Za-z]{1,6}\b|\b(?:share|shares|stock|stocks|equity|equities|"
    r"index|indices|market|markets|price|prices|trading|ticker|nasdaq|nyse|dow|"
    r"s&p|sp500|ftse|dax|nikkei)\b)",
    re.IGNORECASE
)

ADDED_TERM_SET={t.lower() for vals in V31_ADDITIONS.values() for t in vals}
CONF_BASE=1.00
CONF_ADDED=.90
CONF_SPECIAL=1.00
CONF_CONTEXTUAL_MARKET=.75

PI_FEATURE_NAMES=(
    [f"has_{c}" for c in ONTOLOGY_CATEGORIES]
    +["has_up","has_down","has_stable","has_uncertainty"]
    +[f"{c}_up" for c in ONTOLOGY_CATEGORIES]
    +[f"{c}_down" for c in ONTOLOGY_CATEGORIES]
    +[
        "has_beat_expectation","has_miss_expectation",
        "num_concepts","num_directions","num_pairs","num_categories",
        "uncertainty_count","conflict_score","pair_coverage"
    ]
)
PI_DIM=len(PI_FEATURE_NAMES)

def _find_concepts(text_l):
    out=[]
    for m in ONTOLOGY_RE.finditer(text_l):
        term=m.group(0).lower()
        source="v31_added" if term in ADDED_TERM_SET else "v3_base"
        confidence=CONF_ADDED if source=="v31_added" else CONF_BASE
        out.append({
            "term":term,"start":m.start(),"end":m.end(),
            "group":ONTOLOGY_TERM_MAP[term],
            "source":source,"confidence":confidence,
            "synthetic":False
        })
    return out

def _special_events(text_l):
    out=[]
    for m in SPECIAL_EVENT_RE.finditer(text_l):
        term=m.group(0).lower()
        category,direction=SPECIAL_EVENT_V31[term]
        out.append({
            "term":term,"start":m.start(),"end":m.end(),
            "group":category,"implied_direction":direction,
            "source":"special_event","confidence":CONF_SPECIAL,"synthetic":True
        })
    return out

def _has_near_category(text_l,event,concepts):
    for c in concepts:
        if c["group"]!=event["group"]:
            continue
        gap=_gap(c,event)
        if 0<=gap<=MAX_CHAR_DIST and not _crosses_clause_boundary(text_l,c,event):
            return True
    return False

def _has_near_concept(text_l,direction,concepts):
    for c in concepts:
        gap=_gap(c,direction)
        if 0<=gap<=MAX_CHAR_DIST and not _crosses_clause_boundary(text_l,c,direction):
            return True
    return False

def _recover_market_context(text_l,direction,concepts):
    if direction["term"] not in MARKET_MOTION_TERMS:
        return None
    if _has_near_concept(text_l,direction,concepts):
        return None
    lo=max(0,direction["start"]-80)
    hi=min(len(text_l),direction["end"]+80)
    if not MARKET_CONTEXT_RE.search(text_l[lo:hi]):
        return None
    return {
        "term":"<market_context>","start":direction["start"],"end":direction["end"],
        "group":"market","implied_direction":direction["group"],
        "source":"contextual_market","confidence":CONF_CONTEXTUAL_MARKET,"synthetic":True
    }

def _dedupe_concepts(concepts):
    best={}
    for c in concepts:
        key=(c["start"],c["end"],c["group"],c["term"])
        if key not in best or c["confidence"]>best[key]["confidence"]:
            best[key]=c
    return sorted(best.values(),key=lambda x:(x["start"],x["end"],x["group"],x["term"]))

@lru_cache(maxsize=50000)
def _extract_pi_core(text):
    text_l="" if text is None else str(text).lower()

    concepts=_find_concepts(text_l)
    directions_all=_find_mentions(text_l,DIRECTION_RE,DIRECTION_MAP)
    directions=[d for d in directions_all if not _is_negated(text_l,d)]
    uncertainty=_find_mentions(text_l,UNCERTAINTY_RE,UNCERTAINTY_MAP)

    for event in _special_events(text_l):
        if not _has_near_category(text_l,event,concepts):
            concepts.append(event)
    concepts=_dedupe_concepts(concepts)

    for d in directions:
        recovered=_recover_market_context(text_l,d,concepts)
        if recovered is not None:
            concepts.append(recovered)
    concepts=_dedupe_concepts(concepts)

    pairs=[]
    for concept in concepts:
        if concept.get("implied_direction") is not None:
            d={
                "term":concept["term"],"start":concept["start"],"end":concept["end"],
                "group":concept["implied_direction"]
            }
            pairs.append((concept,d,float(concept["confidence"])))
        else:
            d=_nearest_valid_direction(text_l,concept,directions)
            if d is not None:
                pairs.append((concept,d,float(concept["confidence"])))

    feats={name:0.0 for name in PI_FEATURE_NAMES}
    active_categories={c["group"] for c in concepts}

    for category in ONTOLOGY_CATEGORIES:
        feats[f"has_{category}"]=float(category in active_categories)

    feats["has_up"]=float(any(d["group"]=="up" for d in directions))
    feats["has_down"]=float(any(d["group"]=="down" for d in directions))
    feats["has_stable"]=float(any(d["group"]=="stable" for d in directions))
    feats["has_uncertainty"]=float(len(uncertainty)>0)

    up_weight=0.0
    down_weight=0.0

    for concept,direction,confidence in pairs:
        category=concept["group"]
        dgroup=direction["group"]
        if dgroup=="up":
            feats[f"{category}_up"]+=confidence
            up_weight+=confidence
        elif dgroup=="down":
            feats[f"{category}_down"]+=confidence
            down_weight+=confidence

    for category in ONTOLOGY_CATEGORIES:
        feats[f"{category}_up"]=_scaled_count(feats[f"{category}_up"],3)
        feats[f"{category}_down"]=_scaled_count(feats[f"{category}_down"],3)

    beat_terms={"beat","beats","beating"}
    miss_terms={"miss","misses","missed"}
    feats["has_beat_expectation"]=float(
        any(
            c.get("implied_direction")=="up"
            and c["group"]=="expectation"
            and c["term"] in beat_terms for c in concepts
        ) or _contains(text_l,BEAT_EXPECTATION_PATTERNS)
    )
    feats["has_miss_expectation"]=float(
        any(
            c.get("implied_direction")=="down"
            and c["group"]=="expectation"
            and c["term"] in miss_terms for c in concepts
        ) or _contains(text_l,MISS_EXPECTATION_PATTERNS)
    )

    n_concepts=len(concepts)
    n_directions=len(directions)
    n_pairs=len(pairs)
    n_categories=len(active_categories)

    feats["num_concepts"]=_scaled_count(n_concepts,8)
    feats["num_directions"]=_scaled_count(n_directions,8)
    feats["num_pairs"]=_scaled_count(n_pairs,8)
    feats["num_categories"]=_scaled_count(n_categories,5)
    feats["uncertainty_count"]=_scaled_count(len(uncertainty),5)

    directional_weight=up_weight+down_weight
    feats["conflict_score"]=(
        2.0*min(up_weight,down_weight)/directional_weight
        if directional_weight>0 else 0.0
    )

    total_concept_conf=sum(float(c["confidence"]) for c in concepts)
    paired_conf=sum(conf for _,_,conf in pairs)
    feats["pair_coverage"]=(
        min(paired_conf/total_concept_conf,1.0)
        if total_concept_conf>0 else 0.0
    )

    return tuple(float(feats[name]) for name in PI_FEATURE_NAMES)

def extract_pi_features(text):
    return np.asarray(_extract_pi_core(str(text)),dtype=np.float32)

def build_pi_matrix(texts):
    return np.vstack([extract_pi_features(t) for t in texts]).astype(np.float32)

print("Frozen PI version: v3.1")
print("PI_DIM:",PI_DIM)
assert PI_DIM==40

# Mục 5 – Tạo frozen PI v3.1 40D cho dataset đang chạy

def prepare_active_pi():
    pass  # runtime state is held in config

    _cfg.pi={
        "train":build_pi_matrix(_cfg.split["train"]["text"]),
        "val":build_pi_matrix(_cfg.split["val"]["text"]),
        "test":build_pi_matrix(_cfg.split["test"]["text"])
    }

    for part in ["train","val","test"]:
        nonzero=float((_cfg.pi[part]!=0).sum(1).mean())
        zero_rate=float(np.mean((_cfg.pi[part]!=0).sum(1)==0)*100)
        print(
            part,_cfg.pi[part].shape,
            "nonzero/sample =",round(nonzero,2),
            "| zero PI % =",round(zero_rate,2)
        )

    # Mục 10 dùng biến này để tính frequency score.
    _cfg.TRAIN_TOKEN_COUNTS=None
    return _cfg.pi
