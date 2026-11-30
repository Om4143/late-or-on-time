# run as 'python -m streamlit run app.py'

import os
from datetime import datetime, time
from zoneinfo import ZoneInfo

import holidays
import joblib
import pandas as pd
import streamlit as st

# Settings
RUSH_HOURS = [7, 8, 16, 17, 18, 19]        # rush-hour definition
LOW_RISK, HIGH_RISK = 0.3, 0.6             # risk cut-offs 
TRAINED_MONTHS = [4, 5, 6, 7, 8, 9]        
MINUTES_BEFORE, MINUTES_AFTER = 15, 60     # show trains from 15 min before to 60 min after the chosen time
FIRST_RESULTS, MAX_RESULTS = 6, 24         # cards shown first, and after "Show more"
MIN_RUNS = 10                              # a service must have run at least 10 times on that weekday
MERGE_GAP_MIN = 3                          # planned times this close (same line, origin, weekday) = same train
OWN_BUFFER_MIN_RUNS = 20                   # use a train's own buffer only with at least 20 runs
MIN_TRAINS_FACTS = 1000                    # key numbers only from hours / train types with enough trains

GITHUB_URL = "https://github.com/om4143"                            
LINKEDIN_URL = "www.linkedin.com/in/osingh4143"                            
MODELS_TRAINED = {"en": "November 2026", "de": "November 2026"}

cat_A = ["service", "train_group", "line", "origin"]
# Model A (at booking): timetable information only, no weather
num_A = ["hour", "weekday", "month", "is_weekend", "rush_hour", "is_holiday", "stops_before_fra"]
# Model B (train on its way): no month and no weather, plus the live delay
num_B = ["hour", "weekday", "is_weekend", "rush_hour", "is_holiday", "stops_before_fra",
         "prev1_delay", "prev2_delay", "delay_trend"]

CHART_FILES = ["figures/late_by_hour.png", "figures/late_by_train_group.png", "figures/late_by_month.png",
               "figures/late_by_weather.png", "figures/roc_A_vs_B.png"]

# All texts in English and German

TEXT = {
    "en": {
        "title": ":red[:material/train:] Late or On Time?",
        "intro": "Find your train to **Frankfurt Hbf** and see how likely it is to arrive 6+ minutes late. "
                 "Based on real arrivals, April–September 2026.",
        "kpi_arrivals": "arrivals analysed",
        "kpi_late": "arrive 6+ min late",
        "kpi_worst": "late at {hour}:00 (worst hour)",
        "kpi_best": "{group} late (most punctual)",
        "from": "From",
        "any_station": "Any station",
        "from_help": "The train's start station or its last stop before Frankfurt.",
        "to": "To",
        "date": "Date",
        "arrive_around": "Arrive around",
        "holiday": "🎉 {day}, {date} is a public holiday in Hesse: **{name}**.",
        "season_short": "⚠ Based on April–September 2026: treat results for this date as a rough guide.",
        "season_long": "The timetable and the models come from April–September 2026. For other months, trains "
                       "and times may differ (for example after the December timetable change), and the model "
                       "has not learned the season, such as snow, ice or Christmas travel.",
        "results_header": "Trains arriving in Frankfurt Hbf",
        "long_distance": "Long-distance",
        "regional": "Regional",
        "sort_by": "Sort",
        "sort_time": "Sort by arrival time",
        "sort_risk": "Sort by lowest risk",
        "tick_one": "Tick at least one: Long-distance or Regional.",
        "no_trains": "No regular trains found for this station, weekday and time. "
                     "Try another time, or choose 'Any station'.",
        "showing": "Showing {n} of {total} trains arriving {start}–{end}.",
        "show_more": "Show more trains",
        "show_less": "Show fewer trains",
        "route_from": "from {station}",
        "route_last": " · last stop {station}",
        "risk": {"Low": "Low risk", "Medium": "Medium risk", "High": "High risk"},
        "most_reliable": "✓ Most reliable option",
        "late_count": "**{late} of {runs}** runs late",
        "late_count_sub": "same weekday, Apr-Sep",
        "typical": "**{median} min**",
        "typical_sub": "typical delay (median)",
        "buffer_value": "**{buffer} min** + walk",
        "buffer_sub_own": "buffer for this train (9 of 10 runs)",
        "buffer_sub_group": "buffer for {group} trains, {part} (9 of 10)",
        "buffer_none": "**-**",
        "buffer_none_sub": "too few trains for advice",
        "live_box": "On its way? Enter its delay",
        "delay_at": "Delay at {station} (minutes)",
        "last_stop": "the last stop",
        "with_delay": "With this delay:",
        "how_title": "How is the risk calculated?",
        "how_text": "**At booking**, a machine-learning model (Gradient Boosting) estimates the risk from what "
                    "is known in advance: the train type, line, start station, time, weekday, month and public "
                    "holidays. It learned these patterns from about 105,000 arrivals at Frankfurt Hbf between "
                    "April and September 2026.\n\n"
                    "**On the way**, a second model also uses the train's delay at its last stop before "
                    "Frankfurt. This makes the prediction much more accurate.\n\n"
                    "**Late** means arriving 6 or more minutes after the planned time, as in Deutsche Bahn's "
                    "official punctuality figures.\n\n"
                    "The **buffer** is how many minutes of delay covered 9 out of 10 past arrivals: of this exact "
                    "train if it has at least 20 runs, otherwise of all trains of its type at that time of day.",
        "not_today": "Choose today's date to enter a train's live delay.",
        "data_header": "What the data shows",
        "charts": ["By hour", "By train type", "By month", "Weather", "Model A vs B"],
        "chart_findings": [
            "Delays build up during the day: about 19% of trains are late at 5 am, about 51% at 4 pm.",
            "S-Bahn trains are the most punctual (about 15% late); ICEs are late about half the time.",
            "July was the worst month (about 47% late), probably because of construction work.",
            "Heat matters: above 30 °C the late share rises by 12–16 points. Rain adds only 2-3 points.",
            "At booking, the model ranks a late train above an on-time one 72% of the time; "
            "with the live delay, 95% of the time.",
        ],
        "charts_note": "",
        "chart_missing": "Chart not found: {path}",
        "footer": "Independent project, not affiliated with Deutsche Bahn. "
                  "Data: Deutsche Bahn, via piebro/deutsche-bahn-data (Hugging Face), CC BY 4.0. "
                  "Weather analysis: Open-Meteo Historical Weather API. "
                  "Models trained in {trained}. Project by Omveer Singh, WBS Coding School.",
        "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "months": ["January", "February", "March", "April", "May", "June", "July",
                   "August", "September", "October", "November", "December"],
        "date_format": "{d} {month} {y}",
        "day_parts": {"Night (0-5)": "at night", "Morning rush (6-9)": "morning rush",
                      "Midday (10-15)": "midday", "Evening rush (16-19)": "evening rush",
                      "Late evening (20-23)": "late evening"},
        "holiday_language": "en_US",
        "thousands": ",",
    },
    "de": {
        "title": ":red[:material/train:] Pünktlich oder verspätet?",
        "intro": "Finden Sie Ihren Zug nach **Frankfurt Hbf** und sehen Sie, wie wahrscheinlich er "
                 "6 oder mehr Minuten zu spät ankommt. Basierend auf echten Ankünften, April-September 2026.",
        "kpi_arrivals": "Ankünfte ausgewertet",
        "kpi_late": "kommen 6+ Min. zu spät",
        "kpi_worst": "verspätet um {hour} Uhr (schlechteste Stunde)",
        "kpi_best": "{group} verspätet (am pünktlichsten)",
        "from": "Von",
        "any_station": "Alle Bahnhöfe",
        "from_help": "Startbahnhof des Zuges oder sein letzter Halt vor Frankfurt.",
        "to": "Nach",
        "date": "Datum",
        "arrive_around": "Ankunft gegen",
        "holiday": "🎉 {day}, {date} ist in Hessen ein Feiertag: **{name}**.",
        "season_short": "⚠ Basiert auf April-September 2026: Ergebnisse für dieses Datum nur als grober Anhaltspunkt.",
        "season_long": "Fahrplan und Modelle stammen aus April–September 2026. In anderen Monaten können Züge und "
                       "Zeiten abweichen (z. B. nach dem Fahrplanwechsel im Dezember), und das Modell kennt die "
                       "Jahreszeit nicht, etwa Schnee, Eis oder den Weihnachtsverkehr.",
        "results_header": "Ankünfte in Frankfurt Hbf",
        "long_distance": "Fernverkehr",
        "regional": "Regionalverkehr",
        "sort_by": "Sortierung",
        "sort_time": "Nach Ankunftszeit",
        "sort_risk": "Nach geringstem Risiko",
        "tick_one": "Bitte mindestens eins auswählen: Fernverkehr oder Regionalverkehr.",
        "no_trains": "Keine regelmäßigen Züge für diesen Bahnhof, Wochentag und diese Uhrzeit gefunden. "
                     "Versuchen Sie eine andere Uhrzeit oder „Alle Bahnhöfe“.",
        "showing": "{n} von {total} Zügen mit Ankunft zwischen {start} und {end} Uhr.",
        "show_more": "Mehr Züge anzeigen",
        "show_less": "Weniger Züge anzeigen",
        "route_from": "von {station}",
        "route_last": " · letzter Halt {station}",
        "risk": {"Low": "Geringes Risiko", "Medium": "Mittleres Risiko", "High": "Hohes Risiko"},
        "most_reliable": "✓ Zuverlässigste Verbindung",
        "late_count": "**{late} von {runs}** Fahrten verspätet",
        "late_count_sub": "gleicher Wochentag, Apr-Sep",
        "typical": "**{median} Min.**",
        "typical_sub": "typische Verspätung (Median)",
        "buffer_value": "**{buffer} Min.** + Umstieg",
        "buffer_sub_own": "Puffer für diesen Zug (9 von 10 Fahrten)",
        "buffer_sub_group": "Puffer für {group}-Züge, {part} (9 von 10)",
        "buffer_none": "**-**",
        "buffer_none_sub": "zu wenige Züge für eine Empfehlung",
        "live_box": "Unterwegs? Verspätung eingeben",
        "delay_at": "Verspätung in {station} (Minuten)",
        "last_stop": "am letzten Halt",
        "with_delay": "Mit dieser Verspätung:",
        "how_title": "Wie wird das Risiko berechnet?",
        "how_text": "**Bei der Buchung** schätzt ein Machine-Learning-Modell (Gradient Boosting) das Risiko aus "
                    "dem, was im Voraus bekannt ist: Zugart, Linie, Startbahnhof, Uhrzeit, Wochentag, Monat und "
                    "Feiertage. Diese Muster hat es aus rund 105.000 Ankünften in Frankfurt Hbf zwischen April "
                    "und September 2026 gelernt.\n\n"
                    "**Unterwegs** nutzt ein zweites Modell zusätzlich die Verspätung des Zuges an seinem letzten "
                    "Halt vor Frankfurt. Dadurch wird die Vorhersage deutlich genauer.\n\n"
                    "**Verspätet** heißt: Ankunft 6 oder mehr Minuten nach Plan, wie in der offiziellen "
                    "Pünktlichkeitsstatistik der Deutschen Bahn.\n\n"
                    "Der **Puffer** gibt an, wie viele Minuten Verspätung 9 von 10 früheren Ankünften abgedeckt "
                    "hätten: für genau diesen Zug, wenn er mindestens 20 Fahrten hat, sonst für alle Züge seiner "
                    "Art zu dieser Tageszeit.",
        "not_today": "Für die aktuelle Verspätung eines Zuges wählen Sie das heutige Datum.",
        "data_header": "Was die Daten zeigen",
        "charts": ["Nach Uhrzeit", "Nach Zugart", "Nach Monat", "Wetter", "Modell A vs. B"],
        "chart_findings": [
            "Verspätungen bauen sich über den Tag auf: um 5 Uhr sind rund 19 % der Züge verspätet, um 16 Uhr rund 51 %.",
            "S-Bahnen sind am pünktlichsten (rund 15 % verspätet); ICEs sind etwa jedes zweite Mal verspätet.",
            "Juli war der schlechteste Monat (rund 47 % verspätet), vermutlich wegen Bauarbeiten.",
            "Hitze wirkt: über 30 °C steigt der Anteil verspäteter Züge um 12-16 Prozentpunkte. "
            "Regen macht nur 2-3 Punkte aus.",
            "Bei der Buchung ordnet das Modell einen verspäteten Zug in 72 % der Fälle vor einem pünktlichen ein; "
            "mit der aktuellen Verspätung in 95 % der Fälle.",
        ],
        "charts_note": "Die Grafiken sind auf Englisch beschriftet.",
        "chart_missing": "Grafik nicht gefunden: {path}",
        "footer": "Unabhängiges projekt, nicht mit der Deutschen Bahn verbunden. "
                  "Daten: Deutsche Bahn, über piebro/deutsche-bahn-data (Hugging Face), CC BY 4.0. "
                  "Wetteranalyse: Open-Meteo Historical Weather API. "
                  "Modelle trainiert im {trained}. Projekt von Omveer Singh, WBS Coding School.",
        "weekdays": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"],
        "months": ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli",
                   "August", "September", "Oktober", "November", "Dezember"],
        "date_format": "{d}. {month} {y}",
        "day_parts": {"Night (0-5)": "nachts", "Morning rush (6-9)": "morgens im Berufsverkehr",
                      "Midday (10-15)": "mittags", "Evening rush (16-19)": "abends im Berufsverkehr",
                      "Late evening (20-23)": "spätabends"},
        "holiday_language": "de",
        "thousands": ".",
    },
}


def day_part(hour):
    """Same time-of-day groups as the transfer advice (Day 7, Cell 7)."""
    if hour <= 5:
        return "Night (0-5)"
    elif hour <= 9:
        return "Morning rush (6-9)"
    elif hour <= 15:
        return "Midday (10-15)"
    elif hour <= 19:
        return "Evening rush (16-19)"
    else:
        return "Late evening (20-23)"


def risk_level(p):
    if p < LOW_RISK:
        return "Low"
    elif p < HIGH_RISK:
        return "Medium"
    return "High"


def clock(minutes):
    minutes = max(0, min(minutes, 23 * 60 + 59))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# Load models and data once (cached, so the app stays fast)

st.set_page_config(page_title="Late or On Time? Frankfurt Hbf", page_icon="🚆")


@st.cache_resource
def load_models():
    return joblib.load("models/model_A.joblib"), joblib.load("models/model_B.joblib")


@st.cache_data
def load_data():
    return pd.read_parquet("data/features_weather.parquet")


def merge_close_times(d, gap=MERGE_GAP_MIN):
    """The same train is sometimes planned a few minutes earlier or later
    (e.g. during construction work). Times of the same line, origin and weekday
    that are at most `gap` minutes apart are merged into one train, shown at
    its most common time."""
    group = ["line", "train_group", "service", "origin", "weekday"]
    t = d["arrival_planned_time"]
    d["arr_min"] = t.dt.hour * 60 + t.dt.minute
    times = (d.groupby(group + ["arr_min"]).size().rename("n").reset_index()
               .sort_values(group + ["arr_min"]))
    # start a new train whenever the gap to the previous time is too big
    new_train = times.groupby(group)["arr_min"].diff().isna() | \
                (times.groupby(group)["arr_min"].diff() > gap)
    times["train_id"] = new_train.cumsum()
    # each train is shown at the time it ran most often
    usual = (times.sort_values("n", ascending=False)
                  .drop_duplicates("train_id").set_index("train_id")["arr_min"])
    times["usual_min"] = times["train_id"].map(usual)
    d = d.merge(times[group + ["arr_min", "usual_min"]], on=group + ["arr_min"], how="left")
    d["arr_time"] = (d["usual_min"] // 60).map("{:02d}".format) + ":" + \
                    (d["usual_min"] % 60).map("{:02d}".format)
    return d.drop(columns=["arr_min", "usual_min"])


@st.cache_data
def build_timetable(df):
    """One row per regular service: same line, same planned arrival time, same weekday."""
    d = df.copy()
    d["arr_time"] = d["arrival_planned_time"].dt.strftime("%H:%M")
    d["prev1_station"] = d["prev1_station"].fillna("")
    d = merge_close_times(d)
    keys = ["line", "train_group", "service", "arr_time", "weekday"]
    tt = (d.groupby(keys)
            .agg(runs=("is_late", "size"),
                 late_share=("is_late", "mean"),
                 median_delay=("arrival_delay", "median"),
                 origin=("origin", "first"),
                 origin_station=("origin_station", "first"),
                 prev1_station=("prev1_station", "first"),
                 stops_before_fra=("stops_before_fra", "median")))
    tt["own_buffer"] = d.groupby(keys)["arrival_delay"].quantile(0.9)   # this train's 9-of-10 delay
    tt = tt.reset_index()
    tt = tt[tt["runs"] >= MIN_RUNS].copy()
    tt["minutes"] = tt["arr_time"].str[:2].astype(int) * 60 + tt["arr_time"].str[3:].astype(int)
    return tt


@st.cache_data
def build_buffers(df):
    """90% buffer per train type and time of day (fallback when a train has too few runs)."""
    d = df.assign(part=df["hour"].apply(day_part))
    g = d.groupby(["train_group", "part"])["arrival_delay"]
    buffers = g.quantile(0.9).round().astype(int)
    return buffers[g.size() >= 100].to_dict()


@st.cache_data
def key_facts(df):
    """Headline numbers for the top of the page."""
    by_hour = df.groupby("hour")["is_late"].agg(["mean", "size"])
    by_hour = by_hour[by_hour["size"] >= MIN_TRAINS_FACTS]
    by_group = df.groupby("train_group")["is_late"].agg(["mean", "size"])
    by_group = by_group[by_group["size"] >= MIN_TRAINS_FACTS]
    return {"arrivals": len(df),
            "late": df["is_late"].mean(),
            "worst_hour": int(by_hour["mean"].idxmax()),
            "worst_share": by_hour["mean"].max(),
            "best_group": by_group["mean"].idxmin(),
            "best_share": by_group["mean"].min()}


model_A, model_B = load_models()
df = load_data()
timetable = build_timetable(df)
buffers = build_buffers(df)
facts = key_facts(df)
now = datetime.now(ZoneInfo("Europe/Berlin"))

# Header: title on the left, language switch on the right
# (every input has a fixed key, so choices stay when the language changes)

col_title, col_lang = st.columns([4, 1.3])
lang = col_lang.radio("Language", ["en", "de"], horizontal=True, label_visibility="collapsed", key="lang",
                      format_func=lambda code: {"en": "🇬🇧 EN", "de": "🇩🇪 DE"}[code])
T = TEXT[lang]


def pct(p):
    """Percentage in the style of the chosen language: 45% or 45 %."""
    return f"{p:.0%}" if lang == "en" else f"{p * 100:.0f} %"


def risk_badge(p):
    level = risk_level(p)
    colour = {"Low": "green", "Medium": "orange", "High": "red"}[level]
    return f":{colour}[**{T['risk'][level]}**]"


col_title.title(T["title"])
st.write(T["intro"])

# Key numbers
# k1, k2, k3, k4 = st.columns(4)
# k1.metric(T["kpi_arrivals"], f"{facts['arrivals']:,}".replace(",", T["thousands"]))
# k2.metric(T["kpi_late"], pct(facts["late"]))
# k3.metric(T["kpi_worst"].format(hour=facts["worst_hour"]), pct(facts["worst_share"]))
# k4.metric(T["kpi_best"].format(group=facts["best_group"]), pct(facts["best_share"]))

# Search
stations = sorted(set(timetable["origin_station"]) | set(timetable["prev1_station"]) - {""})
ANY = "__any__"
col1, col2 = st.columns(2)
from_station = col1.selectbox(T["from"], [ANY] + stations, help=T["from_help"], key="from_station",
                              format_func=lambda s: T["any_station"] if s == ANY else s)
col2.text_input(T["to"], value="Frankfurt (Main) Hbf", disabled=True)

# Start with today's date and the current time (rounded down to 5 minutes), like a journey planner
default_time = time(now.hour, now.minute - now.minute % 5)
col1, col2 = st.columns(2)
travel_date = col1.date_input(T["date"], value=now.date(), format="DD.MM.YYYY", key="travel_date")
arrival_time = col2.time_input(T["arrive_around"], value=default_time, step=300, key="arrival_time")

weekday = travel_date.weekday()
month = travel_date.month
is_today = travel_date == now.date()
hesse_holidays = holidays.Germany(subdiv="HE", years=travel_date.year, language=T["holiday_language"])
holiday_name = hesse_holidays.get(travel_date)
is_holiday = holiday_name is not None

if is_holiday:
    date_text = T["date_format"].format(d=travel_date.day, month=T["months"][month - 1], y=travel_date.year)
    st.caption(T["holiday"].format(day=T["weekdays"][weekday], date=date_text, name=holiday_name))

if month not in TRAINED_MONTHS:
    st.markdown(f":orange[{T['season_short']}]", help=T["season_long"])   # ? icon with the explanation

# Find matching trains
target = arrival_time.hour * 60 + arrival_time.minute
start, end = target - MINUTES_BEFORE, target + MINUTES_AFTER
found = timetable[(timetable["weekday"] == weekday) &
                  (timetable["minutes"] >= start) & (timetable["minutes"] <= end)]
if from_station != ANY:
    found = found[(found["origin_station"] == from_station) | (found["prev1_station"] == from_station)]

st.subheader(T["results_header"])

# Filter and sort options, on one line
col1, col2, col3 = st.columns([1, 1, 1.6])
show_long = col1.checkbox(T["long_distance"], value=True, key="show_long")
show_regional = col2.checkbox(T["regional"], value=True, key="show_regional")
sort_by = col3.selectbox(T["sort_by"], ["time", "risk"], key="sort_by", label_visibility="collapsed",
                         format_func=lambda s: T["sort_time"] if s == "time" else T["sort_risk"])

allowed = []
if show_long:
    allowed.append("Long-distance")         
if show_regional:
    allowed.append("Regional")
found = found[found["service"].isin(allowed)].reset_index(drop=True)

if "show_all" not in st.session_state:
    st.session_state["show_all"] = False

if len(found) == 0:
    st.info(T["tick_one"] if not allowed else T["no_trains"])
else:
    # Model A risk for every matching train (before sorting, so 'lowest risk' looks at all of them)
    X = found[["service", "train_group", "line", "origin", "stops_before_fra"]].copy()
    X["hour"] = found["minutes"] // 60
    X["weekday"] = weekday
    X["month"] = month
    X["is_weekend"] = int(weekday >= 5)
    X["rush_hour"] = X["hour"].isin(RUSH_HOURS).astype(int)
    X["is_holiday"] = int(is_holiday)
    found["risk"] = model_A.predict_proba(X[cat_A + num_A])[:, 1]
    found = found.join(X[["hour", "is_weekend", "rush_hour", "is_holiday"]])

    if sort_by == "risk":
        found = found.sort_values(["risk", "minutes"])
    else:
        found = found.sort_values(["minutes", "risk"])
    total = len(found)
    limit = MAX_RESULTS if st.session_state["show_all"] else FIRST_RESULTS
    found = found.head(limit)
    best_index = found["risk"].idxmin() if len(found) > 1 else None
    st.caption(T["showing"].format(n=len(found), total=total, start=clock(start), end=clock(end)))

    for idx, r in found.iterrows():
        with st.container(border=True):
            col1, col2, col3 = st.columns([1, 2.4, 1.6])
            col1.markdown(f"### {r['arr_time']}")
            route = T["route_from"].format(station=r["origin_station"])
            if r["prev1_station"] and r["prev1_station"] != r["origin_station"]:
                route += T["route_last"].format(station=r["prev1_station"])
            col2.markdown(f"**{r['line']}**  \n{route}")
            col3.markdown(risk_badge(r["risk"]))
            if idx == best_index:
                col3.markdown(f":green[{T['most_reliable']}]")

            # Three facts side by side: punctuality, typical delay, connection buffer
            hour = r["minutes"] // 60
            runs = int(r["runs"])
            late = round(r["late_share"] * runs)            # e.g. 12 of 22 runs
            median = max(0, round(r["median_delay"]))       # early arrivals count as 0
            if runs >= OWN_BUFFER_MIN_RUNS:
                buffer = max(0, round(r["own_buffer"]))
                buffer_sub = T["buffer_sub_own"]
            else:
                buffer = buffers.get((r["train_group"], day_part(hour)))
                buffer_sub = T["buffer_sub_group"].format(group=r["train_group"],
                                                          part=T["day_parts"][day_part(hour)])

            fact1, fact2, fact3 = st.columns([1.3, 1, 1.3])
            with fact1:
                st.markdown(T["late_count"].format(late=late, runs=runs))
                st.progress(float(r["late_share"]))
                st.caption(T["late_count_sub"])
            with fact2:
                st.markdown(T["typical"].format(median=median))
                st.caption(T["typical_sub"])
            with fact3:
                if buffer is not None:
                    st.markdown(T["buffer_value"].format(buffer=buffer))
                    st.caption(buffer_sub)
                else:
                    st.markdown(T["buffer_none"])
                    st.caption(T["buffer_none_sub"])

            # Live delay only makes sense for trains running today
            if is_today:
                with st.expander(T["live_box"]):
                    delay = st.number_input(T["delay_at"].format(station=r["prev1_station"] or T["last_stop"]),
                                            min_value=-5, max_value=180, value=0,
                                            key=f"delay_{r['line']}_{r['arr_time']}_{idx}")
                    live = pd.DataFrame([r[["service", "train_group", "line", "origin", "stops_before_fra",
                                            "hour", "weekday", "is_weekend", "rush_hour", "is_holiday"]]])
                    live["prev1_delay"] = delay
                    live["prev2_delay"] = delay
                    live["delay_trend"] = 0
                    p_live = model_B.predict_proba(live[cat_A + num_B])[0, 1]
                    st.markdown(f"{T['with_delay']} {risk_badge(p_live)}")

    # Show more / fewer
    if total > FIRST_RESULTS:
        label = T["show_less"] if st.session_state["show_all"] else T["show_more"]
        if st.button(label, key="show_more_button"):
            st.session_state["show_all"] = not st.session_state["show_all"]
            st.rerun()

with st.expander(T["how_title"]):
    st.markdown(T["how_text"])
    if not is_today:
        st.caption(T["not_today"])

# Findings from the analysis
st.subheader(T["data_header"])
if T["charts_note"]:
    st.caption(T["charts_note"])
tabs = st.tabs(T["charts"])
for tab, path, finding in zip(tabs, CHART_FILES, T["chart_findings"]):
    with tab:
        st.markdown(f"**{finding}**")
        if os.path.exists(path):
            st.image(path)
        else:
            st.write(T["chart_missing"].format(path=path))

# Footer
st.divider()
links = []
if GITHUB_URL:
    links.append(f"[GitHub]({GITHUB_URL})")
if LINKEDIN_URL:
    links.append(f"[LinkedIn]({LINKEDIN_URL})")
if links:
    st.markdown(" · ".join(links))
st.caption(T["footer"].format(trained=MODELS_TRAINED[lang]))