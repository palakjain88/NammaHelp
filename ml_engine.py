"""TF-IDF + Logistic Regression classification, danger triage, and formalizer engine for NammaHelp."""

from __future__ import annotations

import difflib
import pickle
import re
from pathlib import Path
from typing import Any

try:
    from spellchecker import SpellChecker as _PySpellChecker
except ImportError:
    _PySpellChecker = None

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
MODEL_VERSION = "1.1"

CATEGORY_TO_BNS_IPC: dict[str, str] = {
    "Cyber & Financial Fraud": "BNS 318(4) | IPC 420",
    "Theft & Snatching": "BNS 303(2) / 304 | IPC 379 / 356",
    "Robbery & Extortion": "BNS 309 / 308 | IPC 392 / 384",
    "Physical Assault & Hurt": "BNS 115(2) / 118(1) | IPC 323 / 324",
    "Criminal Intimidation & Threat": "BNS 351(2) | IPC 506",
    "Stalking & Harassment": "BNS 78 / 79 | IPC 354D / 509",
    "Missing Person / Kidnapping": "BNS 137 | IPC 363",
}

HIGH_PRIORITY_CATEGORIES: set[str] = {
    "Robbery & Extortion",
    "Physical Assault & Hurt",
    "Missing Person / Kidnapping",
}

DANGER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("weapon", re.compile(r"\bweapons?\b", re.IGNORECASE)),
    ("knife", re.compile(r"\b(?:knife|knives)\b", re.IGNORECASE)),
    ("gun", re.compile(r"\bguns?\b", re.IGNORECASE)),
    ("kill", re.compile(r"\bkill(?:ed|ing|s)?\b", re.IGNORECASE)),
    ("threat", re.compile(r"\bthreat(?:s|en|ened|ening)?\b", re.IGNORECASE)),
    ("blood", re.compile(r"\bblood(?:y|ied)?\b", re.IGNORECASE)),
    ("kidnapped", re.compile(r"\bkidnap(?:ped|ping|s)?\b", re.IGNORECASE)),
    ("missing", re.compile(r"\bmissing\b", re.IGNORECASE)),
    ("acid", re.compile(r"\bacids?\b", re.IGNORECASE)),
    ("attack", re.compile(r"\battack(?:ed|ing|s)?\b", re.IGNORECASE)),
    ("suicide", re.compile(r"\bsuicid(?:e|al)\b", re.IGNORECASE)),
]

# Balanced 140-sentence training dataset (20 realistic Indian complaint sentences per category)
TRAINING_DATA: dict[str, list[str]] = {
    "Cyber & Financial Fraud": [
        "Someone called pretending to be bank KYC officer and took Rs 45000 via UPI link.",
        "I scanned a QR code on OLX to receive payment and money got debited from my account.",
        "Scammer sent a fake electricity bill SMS and emptied my savings account after OTP sharing.",
        "Fraudsters cheated me of 1.2 lakh rupees in a fake work from home Telegram task scam.",
        "My credit card was used for unauthorized online shopping transactions without my knowledge.",
        "A person posing as courier customs agent asked me to transfer money for a fake parcel.",
        "Fake customer care number on Google tricked me into installing AnyDesk and stole my bank balance.",
        "I paid advance booking deposit for a rental flat in Bengaluru and the broker blocked my number.",
        "Online loan app agents morphed my photos and cheated me out of extra processing fees.",
        "Someone hacked my WhatsApp account and asked all my friends to send GPay money urgently.",
        "Fake stock trading app promised double returns and froze my withdrawal after I deposited 80000.",
        "Received a phishing link claiming my PAN card would expire and lost cash via netbanking.",
        "Fraud company took Rs 25000 registration fee promising an IT job offer and vanished.",
        "Unknown person did SIM swap fraud and transferred funds through IMPS from my salary account.",
        "E-commerce seller took UPI payment for an iPhone on Instagram and never shipped the product.",
        "My debit card was cloned at an ATM kiosk and multiple withdrawals happened overnight.",
        "Caller impersonated TRAI officer saying my number would be disconnected and extorted bank details.",
        "Crypto investment website turned out to be a scam and blocked my account after deposit.",
        "Someone created a fake matrimony profile and cheated me of money claiming medical emergency.",
        "Phishing email disguised as income tax refund stole my netbanking login and drained my account.",
    ],
    "Theft & Snatching": [
        "Two boys on a scooter snatched my gold chain while I was walking near the park.",
        "My Honda Activa scooter parked outside the metro station was stolen yesterday evening.",
        "Someone pickpocketed my mobile phone from my pocket inside a crowded BMTC bus.",
        "Thieves broke the lock of my house while we were out of town and stole gold ornaments.",
        "My laptop bag with MacBook and passport was stolen from the cafe table when I stepped away.",
        "A biker sped past on 100 Feet Road and snatched my handbag from my shoulder.",
        "My bicycle was stolen from the apartment basement parking lot despite CCTV cameras.",
        "Someone broke my car window glass near the mall and took my briefcase from the back seat.",
        "My wallet containing cash and Aadhaar card was stolen while I was shopping at KR Market.",
        "A thief entered our ground floor balcony at night and took two mobile phones and a watch.",
        "My Royal Enfield bike was lifted from outside my PG hostel between midnight and 5 AM.",
        "While boarding the metro train at Majestic, someone unzipped my backpack and stole my tablet.",
        "Two youths on a motorcycle snatched my mother's mangalsutra near the temple lane.",
        "My parcel delivery packages and shoes were stolen from outside our apartment main door.",
        "Someone stole the battery and spare wheel from my parked car on the service road.",
        "My expensive wristwatch and cash were stolen from the gym locker room.",
        "Pickpockets took my purse at the railway station ticket counter during rush hour.",
        "Burglars cut the window grill of our shop and stole cash from the drawer overnight.",
        "My helmet and riding jacket kept on my bike outside the office were stolen.",
        "A snatching incident happened near the bus stop where a rider pulled my phone from my hand.",
    ],
    "Robbery & Extortion": [
        "Three men blocked my car on the highway, forced me out, and robbed my cash and gold ring.",
        "Local goons came to my shop demanding Rs 20000 monthly protection money to let me open.",
        "Two strangers cornered me in an alley, showed a knife, and looted my phone and wallet.",
        "A person is blackmailing me saying he will leak private photos unless I pay Rs 1 lakh.",
        "Four armed men stopped our cab near the flyover and looted all passenger luggage and cash.",
        "My former business partner forced me at gunpoint to sign blank cheques and property papers.",
        "Extortionists have been calling my shop daily demanding hafta money or they will smash my store.",
        "Robbers entered our house at midnight, tied up the watchman, and looted cash and jewellery.",
        "A gang forced me to withdraw Rs 30000 from an ATM at night under physical coercion.",
        "Unknown caller demanded ransom money claiming he would ruin my family reputation online.",
        "Two men snatched my scooter keys, hit me, and forcefully took my laptop and cash.",
        "Builders at our construction site were stopped by local rowdies demanding extortion money.",
        "I was mugged near the underpass by two assailants who took my watch and wallet by force.",
        "An unknown group threatened to file fake cases against me unless I transferred Rs 50000.",
        "Masked men broke into the petrol bunk office and robbed the night collection cash box.",
        "A man grabbed my collar in the parking lot and forcibly took my gold bracelet and phone.",
        "Someone recorded a morphed video call and is extorting money from me every week.",
        "Two bike-borne robbers stopped me near Sony World signal and looted my belongings by force.",
        "Rowdy elements threatened my cafe staff and forcibly took cash from the billing counter.",
        "A group surrounded me near the railway overbridge and robbed my backpack and cash.",
    ],
    "Physical Assault & Hurt": [
        "My neighbor got drunk and beat me with a wooden stick during a parking argument.",
        "During a road rage incident, a car driver punched me in the face and broke my nose.",
        "A group of four men attacked my brother with iron rods outside the bakery leaving him bleeding.",
        "My landlord pushed my father down the stairs and slapped him when we asked for our deposit.",
        "Two guys hit me on the head with a beer bottle outside the pub causing deep cuts.",
        "Security guard at the gate assaulted our delivery boy with a baton and bruised his arm.",
        "Some miscreants threw stones at our car and physically beat the driver on the main road.",
        "My husband assaulted me physically at home and injured my wrist during an argument.",
        "A coworker punched and kicked me in the office parking lot after a heated dispute.",
        "Bouncers at the club dragged my friend out and thrashed him badly causing fractures.",
        "Neighbors attacked my dog and hit me on the shoulder with a cricket bat when I objected.",
        "Auto driver grabbed me by the neck and beat me over a fare disagreement near the stand.",
        "A mob assaulted our shop helper leaving him unconscious with head injuries.",
        "Relatives barged into our house and violently beat my mother over a land dispute.",
        "Someone splashed hot tea on my face and punched me repeatedly in the market lane.",
        "Two men hit me with a metal chain after my bike accidentally brushed their car bumper.",
        "Hostel seniors beat up my younger brother with belts and sticks inside the room.",
        "A drunken tenant attacked me with a glass shard and cut my left forearm.",
        "Rowdies assaulted our watchman and kicked him in the chest for stopping their entry.",
        "I was violently beaten and injured by unknown persons near the bus stand last night.",
    ],
    "Criminal Intimidation & Threat": [
        "My neighbor threatened to kill my family if we do not withdraw our civil court case.",
        "Local goons warned me of dire consequences if I open my clinic on this street again.",
        "A contractor sent menacing voice messages threatening to burn down my house over dues.",
        "Someone came to my gate and threatened to break my legs if I park my car outside.",
        "My former boss warned he will destroy my career and harm me if I report unpaid salary.",
        "I received threatening phone calls saying I will not reach home safely tonight.",
        "Land mafia men intimidated my elderly parents and warned us to vacate the plot immediately.",
        "A stranger threatened to throw acid on me if I testified as a witness in court.",
        "Loan recovery agents came to my office and threatened to harm my children over EMI delay.",
        "An angry customer warned our staff that he would bring weapons and teach us a lesson.",
        "My brother-in-law threatened to shoot us if we came near the ancestral house again.",
        "Unknown men left a threatening note at our doorstep warning us to leave the locality.",
        "A local politician's aide intimidated me on the phone to silence my RTI complaint.",
        "Someone threatened my wife with serious bodily harm if she speaks to police.",
        "Tenants refused to vacate and threatened to harm my family if we cut their power.",
        "I am receiving constant death threats from an unknown number on WhatsApp.",
        "Goons blocked my driveway and warned me of fatal consequences unless I sell my shop.",
        "A rival vendor threatened to set fire to my food cart if I do business near the college.",
        "Someone threatened to attack me outside the court complex after today's hearing.",
        "Aggressive neighbors keep intimidating us with threats of violence every time we step out.",
    ],
    "Stalking & Harassment": [
        "A man on a bike has been following me every evening from the metro station to my PG.",
        "My ex-colleague keeps calling and texting me from different numbers even after I blocked him.",
        "A group of boys stand near the college gate daily and pass obscene comments at female students.",
        "Someone has been stalking my Instagram profile and sending vulgar messages and pictures.",
        "My neighbor stares through our kitchen window and makes inappropriate gestures whenever I step out.",
        "An unknown man followed my cab for five kilometers and kept knocking on the window at signals.",
        "My manager is sexually harassing me at the workplace with unwanted touching and late night texts.",
        "A stranger keeps waiting outside my apartment gate and tries to talk to me against my will.",
        "Someone created fake social media accounts with my photos and is harassing me online.",
        "A man in the gym repeatedly films me on his phone and follows me toward my home.",
        "Unknown caller makes lewd remarks on phone every night and disconnects when I record.",
        "My former classmate has been tracking my daily commute and showing up at my office cafeteria.",
        "A tenant in our building passes derogatory remarks and whistles whenever women walk past.",
        "Someone keeps sending unwanted gifts and creeping notes to my workplace reception.",
        "A person followed me inside the supermarket aisles and made indecent comments.",
        "Online stalker is messaging all my relatives with fabricated stories to harass me.",
        "Two men on a scooter teased me and blocked my footpath while I was walking home.",
        "A delivery agent saved my personal number from an order and keeps sending harassing texts.",
        "Someone has been peeping into women's PG windows from the opposite terrace at night.",
        "A persistent stalker keeps turning up outside my coaching center despite repeated warnings.",
    ],
    "Missing Person / Kidnapping": [
        "My 14 year old daughter went to school this morning and has not returned home since 4 PM.",
        "My elderly father who suffers from dementia wandered out of the house and is untraceable.",
        "Two men pulled a young boy into a white van near the bus stop and sped away.",
        "My college roommate left for Whitefield two days ago and his phone has been switched off since.",
        "A stranger kidnapped my 6 year old son from the apartment playground this evening.",
        "My sister did not return from her office shift last night and nobody has seen her.",
        "Witnesses saw two men forcefully abducting a woman into an auto rickshaw near the junction.",
        "My brother has been missing since Sunday after he went for a morning jog near Lalbagh.",
        "Our domestic helper's teenage son went to the grocery shop and never came back.",
        "Kidnappers called from an unknown number claiming they have abducted my nephew.",
        "My friend went missing after boarding an outstation bus from Majestic and cannot be reached.",
        "A child wearing a blue school uniform vanished from outside the tuition center.",
        "Unknown persons forcefully took my cousin in a car following a family dispute.",
        "My grandfather left for the temple at 7 AM and has gone missing without his phone.",
        "A woman was abducted from outside her hostel gate by men in a black SUV.",
        "My 17 year old brother ran away or went missing after leaving a note at home yesterday.",
        "Someone lured my minor niece away from the fairground and abducted her.",
        "My husband did not return from his night duty and his vehicle was found abandoned.",
        "A toddler went missing from the railway platform while we were buying tickets.",
        "Two armed men kidnapped the shop owner from his parking lot and drove toward the highway.",
    ],
}

_CASUAL_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpls\b|\bplz\b", re.IGNORECASE), "please"),
    (re.compile(r"\bu\b", re.IGNORECASE), "you"),
    (re.compile(r"\bur\b", re.IGNORECASE), "your"),
    (re.compile(r"\babt\b", re.IGNORECASE), "about"),
    (re.compile(r"\bbcoz\b|\bcos\b|\bcuz\b", re.IGNORECASE), "because"),
    (re.compile(r"\bmsg\b", re.IGNORECASE), "message"),
    (re.compile(r"\bmsgs\b", re.IGNORECASE), "messages"),
    (re.compile(r"\bph\b", re.IGNORECASE), "phone"),
    (re.compile(r"\bamt\b", re.IGNORECASE), "amount"),
    (re.compile(r"\brs\.?\s*", re.IGNORECASE), "INR "),
    (re.compile(r"\bfrnd\b|\bfrind\b", re.IGNORECASE), "friend"),
    (re.compile(r"\bfrnds\b|\bfrinds\b", re.IGNORECASE), "friends"),
    (re.compile(r"\bspmeone\b|\bsmone\b|\bsomene\b|\bsomeon\b", re.IGNORECASE), "someone"),
    (re.compile(r"\bthrethened\b|\bthreatend\b|\bthretened\b", re.IGNORECASE), "threatened"),
    (re.compile(r"\bthret\b|\bthreet\b", re.IGNORECASE), "threat"),
    (re.compile(r"\bdidnt\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bdont\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwont\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bim\b|\bi'm\b", re.IGNORECASE), "I am"),
    (re.compile(r"\bive\b|\bi've\b", re.IGNORECASE), "I have"),
    (re.compile(r"\bguys\b|\bdudes\b", re.IGNORECASE), "individuals"),
    (re.compile(r"\bguy\b", re.IGNORECASE), "person"),
    (re.compile(r"\bknif\b", re.IGNORECASE), "knife"),
    (re.compile(r"\bwepn\b|\bwepon\b", re.IGNORECASE), "weapon"),
    (re.compile(r"\batack\b|\battck\b", re.IGNORECASE), "attack"),
    (re.compile(r"\batacked\b|\battcked\b", re.IGNORECASE), "attacked"),
    (re.compile(r"\bstlen\b|\bstoln\b", re.IGNORECASE), "stolen"),
    (re.compile(r"\bsnached\b|\bsnachd\b", re.IGNORECASE), "snatched"),
    (re.compile(r"\brobbd\b|\brobery\b", re.IGNORECASE), "robbed"),
    (re.compile(r"\bharased\b|\bharrased\b", re.IGNORECASE), "harassed"),
    (re.compile(r"\bharasment\b|\bharrasment\b", re.IGNORECASE), "harassment"),
    (re.compile(r"\bacount\b|\baccnt\b", re.IGNORECASE), "account"),
    (re.compile(r"\bmony\b|\bmney\b", re.IGNORECASE), "money"),
    (re.compile(r"\brecieved\b", re.IGNORECASE), "received"),
    (re.compile(r"\boccured\b", re.IGNORECASE), "occurred"),
    (re.compile(r"\bpolice\s+please\b", re.IGNORECASE), "police"),
    (re.compile(r"\bkindly\s+help\b", re.IGNORECASE), "kindly intervene and take necessary legal action"),
]

_EXTRA_VALID_WORDS: set[str] = {
    "about", "above", "account", "action", "after", "afternoon", "again", "against",
    "almost", "alone", "along", "already", "also", "although", "always", "among",
    "amount", "angry", "another", "anyone", "anything", "apartment", "around", "asked",
    "asking", "assault", "assaulted", "attack", "attacked", "attempt", "attempted",
    "away", "back", "bank", "beaten", "because", "been", "before", "behind", "being",
    "below", "between", "bicycle", "bike", "black", "bleeding", "blocked", "blood",
    "boarding", "brother", "building", "business", "called", "calling", "came",
    "camera", "cannot", "cash", "cheated", "cheating", "child", "children", "closed",
    "colleague", "college", "coming", "complaint", "constantly", "could", "counter",
    "cousin", "credit", "crime", "cyber", "damage", "damaged", "danger", "daughter",
    "dead", "death", "debit", "debited", "delivered", "delivery", "demanded",
    "demanding", "deposit", "deposited", "details", "device", "did", "disappeared",
    "doctor", "doing", "door", "down", "driver", "driving", "drunk", "during",
    "each", "earlier", "early", "elderly", "email", "emergency", "entered", "evening",
    "every", "everyone", "everything", "evidence", "extortion", "face", "family",
    "father", "fear", "female", "filed", "filing", "financial", "first", "flat",
    "follow", "followed", "following", "forced", "forcibly", "found", "fraud",
    "fraudulent", "friend", "friends", "from", "front", "gave", "getting", "girl",
    "given", "giving", "going", "gold", "gone", "good", "grabbed", "group", "guard",
    "happened", "harassed", "harassing", "harassment", "harm", "have", "having",
    "head", "help", "here", "highway", "hitting", "home", "hospital", "hostel",
    "hours", "house", "hurt", "husband", "immediately", "incident", "including",
    "individual", "individuals", "injured", "injury", "inside", "instead", "into",
    "intimidated", "intimidating", "intimidation", "investment", "issue", "issued",
    "just", "keep", "keeping", "kept", "kicked", "kidnapped", "kidnapping", "killed",
    "killing", "kindly", "knife", "know", "known", "landlord", "laptop", "last",
    "late", "later", "leaving", "left", "legal", "less", "link", "local", "location",
    "locked", "lonely", "looking", "looted", "lost", "made", "main", "make", "making",
    "manager", "many", "market", "matter", "maybe", "medical", "menacing", "message",
    "messages", "messaging", "metro", "midnight", "minor", "missing", "mobile",
    "money", "more", "morning", "most", "mother", "motorcycle", "much", "must",
    "name", "near", "nearby", "need", "neighbor", "neighbour", "never", "next",
    "night", "nobody", "noise", "none", "nothing", "notice", "number", "numbers",
    "objected", "obscene", "occurred", "office", "officer", "offline", "often",
    "online", "only", "open", "opened", "order", "other", "others", "outside",
    "over", "paid", "parked", "parking", "part", "passing", "password", "payment",
    "people", "person", "personal", "persons", "phone", "photos", "physical",
    "physically", "pickpocketed", "place", "platform", "please", "pocket", "police",
    "post", "posted", "power", "present", "private", "problem", "profile",
    "promised", "property", "protection", "public", "pulled", "punched", "purse",
    "push", "pushed", "putting", "quickly", "quite", "railway", "ransom", "reached",
    "received", "receiving", "recover", "recovery", "refused", "regarding",
    "register", "registered", "relatives", "remarks", "repeatedly", "report",
    "reported", "request", "requested", "resident", "returned", "returning", "ride",
    "rider", "riding", "right", "road", "robbed", "robbery", "room", "roommate",
    "rupees", "safe", "safely", "said", "salary", "same", "saved", "saying", "scam",
    "scammer", "school", "scooter", "second", "security", "seeing", "seen", "self",
    "selling", "send", "sending", "sent", "serious", "several", "severe", "shared",
    "sharing", "shop", "shortly", "should", "shoulder", "shouted", "shouting",
    "showed", "showing", "signal", "since", "sister", "site", "slapped", "small",
    "smashed", "snatched", "snatching", "social", "some", "someone", "something",
    "sometimes", "soon", "sorry", "speak", "speaking", "sped", "stalked", "stalker",
    "stalking", "standing", "started", "station", "staying", "stepped", "stick",
    "still", "stole", "stolen", "stones", "stop", "stopped", "store", "stranger",
    "street", "stuck", "students", "submitted", "suddenly", "suicide", "support",
    "sure", "suspected", "switched", "taken", "taking", "talk", "talking", "teased",
    "telling", "temple", "tenant", "text", "texting", "texts", "than", "that",
    "their", "them", "then", "there", "these", "they", "thief", "thieves", "thing",
    "things", "think", "this", "those", "threat", "threaten", "threatened",
    "threatening", "threats", "three", "threw", "through", "time", "times", "today",
    "together", "told", "tonight", "took", "toward", "towards", "traffic",
    "transaction", "transactions", "transfer", "transferred", "tried", "trying",
    "turned", "twice", "unauthorized", "under", "unknown", "unless", "until",
    "untraceable", "unwanted", "urgent", "urgently", "used", "using", "vanished",
    "vehicle", "verbal", "verbally", "very", "video", "violent", "violently",
    "visit", "visited", "voice", "vulgar", "waiting", "walk", "walked", "walking",
    "wallet", "want", "wanted", "warned", "warning", "watch", "watchman", "weapon",
    "weapons", "week", "weeks", "went", "were", "what", "when", "where", "which",
    "while", "white", "whole", "whom", "whose", "wife", "will", "window", "with",
    "withdraw", "withdrawal", "within", "without", "witness", "witnesses", "woman",
    "women", "word", "words", "work", "working", "workplace", "would", "wrist",
    "wrong", "year", "years", "yesterday", "young", "your", "youths",
}

_MODEL_CACHE: tuple[Pipeline, float] | None = None


def _build_training_corpus() -> tuple[list[str], list[str]]:
    """Flatten the balanced TRAINING_DATA mapping into parallel text and label lists."""
    texts: list[str] = []
    labels: list[str] = []
    for category, sentences in TRAINING_DATA.items():
        for sentence in sentences:
            texts.append(sentence)
            labels.append(category)
    return texts, labels


def train_and_load_model(force_retrain: bool = False) -> tuple[Pipeline, float]:
    """Train or load the cached TF-IDF + LogisticRegression model and validation accuracy (%)."""
    global _MODEL_CACHE

    if not force_retrain and _MODEL_CACHE is not None:
        return _MODEL_CACHE

    if not force_retrain and MODEL_PATH.exists():
        try:
            with MODEL_PATH.open("rb") as fh:
                payload = pickle.load(fh)
            if (
                isinstance(payload, dict)
                and payload.get("version") == MODEL_VERSION
                and isinstance(payload.get("pipeline"), Pipeline)
                and isinstance(payload.get("accuracy"), (int, float))
            ):
                _MODEL_CACHE = (payload["pipeline"], float(payload["accuracy"]))
                return _MODEL_CACHE
        except (OSError, pickle.PickleError, EOFError, AttributeError):
            pass

    texts, labels = _build_training_corpus()

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=5.0,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring="accuracy")
    val_accuracy = round(float(cv_scores.mean()) * 100.0, 1)

    pipeline.fit(texts, labels)

    try:
        with MODEL_PATH.open("wb") as fh:
            pickle.dump(
                {
                    "version": MODEL_VERSION,
                    "pipeline": pipeline,
                    "accuracy": val_accuracy,
                },
                fh,
            )
    except OSError:
        pass

    _MODEL_CACHE = (pipeline, val_accuracy)
    return _MODEL_CACHE


def _detect_danger_triggers(raw_text: str) -> list[str]:
    """Return ordered canonical danger keywords matched in the complaint text."""
    triggers: list[str] = []
    for keyword, pattern in DANGER_PATTERNS:
        if pattern.search(raw_text):
            triggers.append(keyword)
    return triggers


def _determine_priority(ai_category: str, triggers: list[str]) -> str:
    """Determine triage priority from danger keywords and predicted category."""
    if triggers:
        return "CRITICAL"
    if ai_category in HIGH_PRIORITY_CATEGORIES:
        return "HIGH"
    return "NORMAL"


_PRESERVED_ACRONYMS: dict[str, str] = {
    "upi": "UPI",
    "kyc": "KYC",
    "sbi": "SBI",
    "fir": "FIR",
    "bns": "BNS",
    "ipc": "IPC",
    "otp": "OTP",
    "atm": "ATM",
    "sms": "SMS",
    "bmtc": "BMTC",
    "ceir": "CEIR",
    "anpr": "ANPR",
    "rti": "RTI",
    "pg": "PG",
    "suv": "SUV",
    "emi": "EMI",
    "pan": "PAN",
    "trai": "TRAI",
    "olx": "OLX",
    "imps": "IMPS",
    "bbmp": "BBMP",
    "ksp": "KSP",
    "inr": "INR",
    "gpay": "GPay",
    "id": "ID",
}

_PRESERVED_PROPER_NOUNS: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bangalore",
    "indiranagar": "Indiranagar",
    "koramangala": "Koramangala",
    "whitefield": "Whitefield",
    "jayanagar": "Jayanagar",
    "malleshwaram": "Malleshwaram",
    "majestic": "Majestic",
    "upparpet": "Upparpet",
    "lalbagh": "Lalbagh",
    "kempegowda": "Kempegowda",
    "sampige": "Sampige",
    "itpl": "ITPL",
    "karnataka": "Karnataka",
    "whatsapp": "WhatsApp",
    "instagram": "Instagram",
    "telegram": "Telegram",
    "anydesk": "AnyDesk",
    "samsung": "Samsung",
    "iphone": "iPhone",
    "macbook": "MacBook",
    "activa": "Activa",
    "honda": "Honda",
    "pulsar": "Pulsar",
    "enfield": "Enfield",
    "volvo": "Volvo",
}


def _build_domain_vocabulary() -> list[str]:
    """Build sorted vocabulary for fuzzy typo repair in complaint drafts."""
    words: set[str] = set(_EXTRA_VALID_WORDS)
    for sentences in TRAINING_DATA.values():
        for sentence in sentences:
            for token in re.findall(r"[a-zA-Z]+", sentence):
                if len(token) >= 4 and token.islower():
                    words.add(token)
    return sorted(words)


_SPELLCHECK_VOCAB: list[str] = _build_domain_vocabulary()
_SPELLCHECK_SET: set[str] = set(_SPELLCHECK_VOCAB)
_SPELLCHECKER_INSTANCE: Any = None


def _get_pyspellchecker() -> Any:
    """Lazily initialize optional pyspellchecker with domain terms whitelisted."""
    global _SPELLCHECKER_INSTANCE
    if _PySpellChecker is None:
        return None
    if _SPELLCHECKER_INSTANCE is None:
        checker = _PySpellChecker()
        checker.word_frequency.load_words(
            list(_SPELLCHECK_SET)
            + list(_PRESERVED_ACRONYMS.keys())
            + list(_PRESERVED_PROPER_NOUNS.keys())
        )
        _SPELLCHECKER_INSTANCE = checker
    return _SPELLCHECKER_INSTANCE


def _spellcheck_sentence_tokens(text: str) -> str:
    """Repair common spelling typos offline while preserving locations, numbers, and acronyms."""
    parts = re.split(r"(\b[A-Za-z0-9_-]+\b)", text)
    at_sentence_start = True
    out: list[str] = []
    checker = _get_pyspellchecker()

    for part in parts:
        if not part:
            continue
        if re.fullmatch(r"[A-Za-z]+", part):
            lower = part.lower()
            if lower == "i":
                out.append("I")
            elif lower in _PRESERVED_ACRONYMS:
                out.append(_PRESERVED_ACRONYMS[lower])
            elif lower in _PRESERVED_PROPER_NOUNS:
                out.append(_PRESERVED_PROPER_NOUNS[lower])
            elif part.isupper() and len(part) <= 6:
                out.append(part)
            elif (
                len(part) >= 4
                and (at_sentence_start or part.islower())
                and lower not in _SPELLCHECK_SET
            ):
                corrected: str | None = None
                if checker is not None and lower in checker.unknown([lower]):
                    candidate = checker.correction(lower)
                    if candidate and candidate != lower:
                        corrected = candidate
                if corrected is None:
                    match = difflib.get_close_matches(lower, _SPELLCHECK_VOCAB, n=1, cutoff=0.82)
                    if match:
                        corrected = match[0]
                if corrected:
                    if part[0].isupper() or at_sentence_start:
                        corrected = corrected[0].upper() + corrected[1:]
                    out.append(corrected)
                else:
                    out.append(part)
            else:
                out.append(part)
            at_sentence_start = False
        elif re.fullmatch(r"[A-Za-z0-9_-]+", part):
            # Preserve currency numbers, registration plates, and alphanumeric IDs verbatim
            out.append(part)
            at_sentence_start = False
        else:
            out.append(part)
            if re.search(r"[.!?]", part):
                at_sentence_start = True

    return "".join(out)


def clean_and_correct_text(raw_text: str) -> str:
    """Sanitize typos, casual slang, punctuation, and sentence casing while preserving entities."""
    cleaned = " ".join(raw_text.strip().split())
    for pattern, replacement in _CASUAL_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)

    cleaned = _spellcheck_sentence_tokens(cleaned)
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])(?=[A-Za-z0-9])", r"\1 ", cleaned)
    cleaned = re.sub(r"[!?]{2,}", ".", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    # Capitalize the first character of every sentence
    cleaned = re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        cleaned,
    )
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


_clean_casual_text = clean_and_correct_text


def _formalize_complaint(
    raw_text: str,
    citizen_name: str,
    location: str,
    incident_date: str,
    ai_category: str,
    bns_ipc_code: str,
    priority: str,
) -> str:
    """Generate a structured, formal police complaint draft from citizen input."""
    formal_narrative = _clean_casual_text(raw_text)
    return (
        "To,\n"
        "The Station House Officer (SHO),\n"
        "Jurisdictional Police Station, Bengaluru City Police.\n\n"
        f"Subject: Formal Complaint regarding {ai_category} ({bns_ipc_code}) — Priority: {priority}\n\n"
        "Respected Sir/Madam,\n\n"
        f"I, {citizen_name}, hereby submit this formal complaint regarding an incident that occurred "
        f"at {location} on {incident_date}.\n\n"
        "Statement of Facts:\n"
        f"On {incident_date} at {location}, the complainant submits the following facts: {formal_narrative}\n\n"
        f"Based on the nature of the incident, this matter falls under {ai_category} "
        f"(applicable provisions: {bns_ipc_code}). I request your good office to kindly register "
        "this complaint, preserve any relevant CCTV/digital evidence, and initiate necessary "
        "investigation and legal action at the earliest.\n\n"
        "Yours faithfully,\n"
        f"{citizen_name}"
    )


def _summarize_complaint(
    raw_text: str,
    ai_category: str,
    bns_ipc_code: str,
    location: str,
    incident_date: str,
    priority: str,
    triggers: list[str],
) -> str:
    """Generate a concise 2-line summary for the Police Triage Portal."""
    line1 = f"[{priority}] {ai_category} ({bns_ipc_code}) reported at {location} on {incident_date}."

    normalized_text = " ".join(raw_text.strip().split())
    max_len = 135
    if len(normalized_text) > max_len:
        snippet = normalized_text[:max_len].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
    else:
        snippet = normalized_text

    if triggers:
        line2 = f"Incident: {snippet} | Danger triggers: {', '.join(triggers)}."
    else:
        line2 = f"Incident: {snippet}"

    return f"{line1}\n{line2}"


def analyze_complaint(
    raw_text: str,
    citizen_name: str,
    location: str,
    incident_date: str,
) -> dict[str, Any]:
    """Spell-correct, classify, detect danger triggers, and generate formal draft & summary."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Complaint description (raw_text) cannot be empty.")

    clean_name = (citizen_name or "").strip() or "Complainant"
    clean_location = (location or "").strip() or "Bengaluru"
    clean_date = (incident_date or "").strip() or "Not Specified"
    clean_raw = raw_text.strip()
    corrected_text = clean_and_correct_text(clean_raw)

    model, _ = train_and_load_model()

    probabilities = model.predict_proba([corrected_text])[0]
    classes = list(model.classes_)
    best_idx = int(probabilities.argmax())

    ai_category = str(classes[best_idx])
    confidence = round(float(probabilities[best_idx]) * 100.0, 1)
    bns_ipc_code = CATEGORY_TO_BNS_IPC.get(ai_category, "Pending Classification")

    triggers_raw = _detect_danger_triggers(clean_raw)
    triggers_corr = _detect_danger_triggers(corrected_text)
    triggers = list(dict.fromkeys([*triggers_raw, *triggers_corr]))
    priority = _determine_priority(ai_category, triggers)

    formal_text = _formalize_complaint(
        raw_text=corrected_text,
        citizen_name=clean_name,
        location=clean_location,
        incident_date=clean_date,
        ai_category=ai_category,
        bns_ipc_code=bns_ipc_code,
        priority=priority,
    )
    ai_summary = _summarize_complaint(
        raw_text=corrected_text,
        ai_category=ai_category,
        bns_ipc_code=bns_ipc_code,
        location=clean_location,
        incident_date=clean_date,
        priority=priority,
        triggers=triggers,
    )

    return {
        "formal_text": formal_text,
        "ai_summary": ai_summary,
        "ai_category": ai_category,
        "bns_ipc_code": bns_ipc_code,
        "confidence": confidence,
        "priority": priority,
        "triggers": triggers,
    }
