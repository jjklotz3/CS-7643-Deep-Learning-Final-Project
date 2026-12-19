# CS-7643-Project-KKB
Repo for our 2026 Deep Learning Project. Members: Samuel Kearns, Justin Klotz, Thomas Brandenburg.

## Abstract
Basketball is a sport built on positioning and timing, requiring players to adhere to a set of rules and strategies
collective to outscore their opponent. With the rise of advanced sports analytics and widely available player movement data, interest in forecasting basketball player movements as apart of analyzing games has risen. Analysis requires modeling how each player moves over time (temporal relationships) and how players respond to one another during a given possession (spatial relationships). To capture both of these relationships, we use a probabilistic learned model built on a conditional variational autoencoder (CVAE) architecture. The CVAE uses graph attention (GAT) layers to capture spatial relationships between agents and gated recurrent units (GRUs) to capture temporal relationships across all frames of the trajectory. We compare our method with a deterministic physics based model built on an Extended Kalman Filter (EKF) to compare whether adding spatial relationships increases accuracy of player forecasting. Using 50 NBA games form the SportsVU dataset, we forecast 1-4s of future trajectory using a 2s prior trajectory windows. At the 4s horizon, the CVAE approximately reduces Average Displacement Error
(ADE) by 10% and Final Displacement Error (FDE) by about 30% relative to the EKF with the two models performing similarly at 1-2s horizons. Our results confirm
that learned models accounting for spatial relationships increase forecasting performance at longer horizons with caveats. 

## Report
Full write-up: [Project_Report___CS_7643.pdf](Project_Report___CS_7643.pdf)

## Train the model

```bash
pip install -r requirements.txt
python src/train.py
```

Uses the tracking files in `data/`. The first run saves training examples to `data/training_examples/`.
