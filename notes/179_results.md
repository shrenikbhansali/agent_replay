# Same options across clients do not guarantee immediate personalization

[Plan](179_shared_pre.md) · [Joint](../results/cl/sharedmenu_olmo1_joint/choices_mean.csv) · [Shuffled order](../results/cl/sharedmenu_olmo1_shuffle/choices_mean.csv). CPU 7786716 and 7786717. Both OLMo 2 1B schedules train on identical examples. Joint places people with the same menu together. Shuffled order permutes complete examples. Every person keeps their true preferences in both arms. In contrast, the intervention in [181](181_results.md) changes the assignment of people to their preferences.

|Schedule|Phase|Old per order|Old both orders|Old both range|Old valid|New both orders|Old centered fit|
|---|---|---:|---:|---|---:|---:|---:|
|Joint|Initial|50.54|32.71|29.69–34.57|98.80|31.80|65.62|
|Joint|New only|61.02|52.77|46.48–61.62|99.72|81.18|60.42|
|Joint|Restricted|58.09|46.22|35.84–55.47|99.66|55.57|69.79|
|Joint|Agreement|58.56|48.50|43.85–50.88|99.64|60.22|65.62|
|Joint|Alternating|54.20|45.83|39.84–55.86|99.71|50.55|64.58|
|Joint|Replay|94.35|91.54|81.74–98.24|99.45|93.75|95.83|
|Shuffled order|Initial|52.77|37.70|34.86–39.26|99.12|33.07|77.08|
|Shuffled order|New only|71.86|68.26|66.11–69.92|99.43|99.15|76.04|
|Shuffled order|Restricted|73.27|68.75|67.48–71.09|99.40|96.42|73.96|
|Shuffled order|Agreement|71.50|68.65|60.64–74.41|99.66|99.09|72.92|
|Shuffled order|Alternating|70.49|65.04|59.08–70.51|99.41|97.01|73.96|
|Shuffled order|Replay|99.35|99.02|98.83–99.41|99.35|99.02|100|

Percent, equal weight per split and history. Both acquisition forecasts miss. Initial joint ordering underperforms by 4.99 points on both-order accuracy. Stable new clients bring a large gain to the first cohort even with no further experience of the latter. This is transfer from weak initial performance, an important alternative to preservation or repair after loss. No decline relative to initialization under eligibility constraints. Explicit replay and shuffled example order are stronger than the history-free solutions here. Omitting public rank badges yields old-client per-order accuracy from 49.54 to 53.39% even with replay. The generated action depends on how the offers are presented.
