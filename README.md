# Late or On Time?

Predicting whether a train will arrive late at Frankfurt Hbf.

**Try the app:** https://late-or-on-time.streamlit.app

![Screenshot of the Late or On Time? app](figures/app_screenshot.png)

This is my final project for the Data Science Bootcamp at WBS Coding School (November 2026).

## Why this project

Anyone who travels by train in Germany knows the feeling: you have a tight connection and your train is running late. Journey planners show you a delay once it's happening, but when you book, nobody tells you how reliable that train usually is.

So I asked two questions:

1. **Before I travel:** how likely is my train to arrive late in Frankfurt?
2. **While the train is on its way:** if it's already a few minutes late, will it still be late when it arrives?

And a practical one: how much time should I plan for a connection?

## The data

- Deutsche Bahn timetable data from the open dataset [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) on Hugging Face (CC BY 4.0)
- April to September 2026, all trains arriving at Frankfurt (Main) Hbf
- After cleaning: about **105,000 arrivals**
- Weather data for Frankfurt from [Open-Meteo](https://open-meteo.com/)

A train counts as **late** if it arrives **6 minutes or more** after its planned time. This is the same definition Deutsche Bahn uses in its punctuality statistics.

A few things I had to fix along the way:
- The delay column in the dataset is the *departure* delay for trains that continue after Frankfurt, so I calculated the real arrival delay from the planned and actual arrival times.
- The train ID repeats every day, so I built my own ID for each run to link a train to its previous stops.
- I removed cancelled trains, replacement buses and obvious data errors.

## What I found

- **Delays build up during the day.** At 5 am about 1 in 5 trains is late, at 4 pm it's every second train.
- **The train type matters a lot.** S-Bahn trains are late about 15% of the time, ICEs about 51%.
- **Heat makes it worse.** On days above 30 °C, clearly more trains are late, even at the same hour and in the same month. Rain barely matters.

## The models

I trained two classification models with scikit-learn (Gradient Boosting). I trained them on April to August and tested them on September, a month they had never seen.

| Model | When you use it | Main inputs | ROC-AUC |
|---|---|---|---|
| **A: at booking** | When planning a trip | hour, weekday, month, train type, line, origin, stops before Frankfurt, holidays | 0.72 |
| **B: on its way** | When the train is already running | the same, plus the delay at the last one or two stops | 0.95 |

Model A gives a useful warning but makes many false alarms. Model B is much more reliable, because the delay at the previous stop says a lot about the arrival.

I also tested weather as a feature, but it didn't improve the models, so I left it out.

## The app

The Streamlit app works like a journey planner:

- Choose where you're coming from, the date and the time you want to arrive
- See every train arriving in Frankfurt around that time, with a **Low / Medium / High** risk level
- For each train: how often it was late, its typical delay, and how many minutes to plan for a connection (enough for 9 out of 10 days)
- If the train is running today, enter its current delay and see the updated risk
- Available in English and German

## Presentation

The slides from my final presentation (5 minutes, with a live demo) are here: [presentation/Late_or_On_Time.pdf](presentation/Late_or_On_Time.pdf)

## Run it yourself

```bash
git clone https://github.com/Om4143/late-or-on-time.git
cd late-or-on-time
pip install -r requirements.txt
python -m streamlit run app.py
```

The app needs the trained models in `models/` and the prepared data in `data/`. The notebooks show how to download the raw data and create both.

## Project structure

```
├── app.py                 # Streamlit app
├── notebooks/             # step by step: data download, cleaning, features, EDA, weather, models
├── models/                # trained models
├── data/                  # prepared featured data
├── presentation/          # final presentation slides (PDF)
├── figures/               # findings (EDA)
├── results/               # model scores
└── requirements.txt
```

## Limitations

- The models have only seen spring and summer. For winter dates, the results are a rough guide.
- Only trains arriving at Frankfurt Hbf are covered.
- The risk level is good for comparing trains, but it is not an exact probability.
- The live delay has to be entered by hand.

## What I'd do next

- Train on a full year, including winter and the December timetable change
- Connect Deutsche Bahn's live data
- Predict the delay in minutes, not only late or on time
- Add more stations

## Tools

Python, DuckDB, pandas, scikit-learn, matplotlib, Streamlit

## Credits

- Train data: [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data), based on Deutsche Bahn open data (CC BY 4.0)
- Weather data: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)

This is an independent project and is not affiliated with Deutsche Bahn.

## Contact

Omveer Singh
[LinkedIn](https://www.linkedin.com/in/osingh4143)