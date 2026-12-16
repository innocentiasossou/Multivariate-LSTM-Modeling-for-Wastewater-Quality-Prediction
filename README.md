# Multivariate LSTM Modeling for Wastewater Quality Prediction
Sophie Laruelle, Innocentia Bénédicta Sossou
2026-10-06

[![build and
publish](https://github.com/computorg/template-computo-r/actions/workflows/build.yml/badge.svg)](https://github.com/computorg/template-computo-r/actions/workflows/build.yml)
[![Creative Commons
License](https://i.creativecommons.org/l/by/4.0/80x15.png)](http://creativecommons.org/licenses/by/4.0/)

### Authors

- [Sophie Laruelle](https://perso.math.u-pem.fr/laruelle.sophie/) (Univ
  Paris Est Creteil, Univ Gustave Eiffel, CNRS, LAMA UMR8050, F-94010
  Creteil, France)
- [Innocentia Bénédicta
  Sossou](https://sites.google.com/view/innocentia-sossou-en/home) (Univ
  Paris Est Creteil, Univ Gustave Eiffel, CNRS, LAMA UMR8050, F-94010
  Creteil, France)

### Abstract

The proposed approach relies on high-frequency multivariate time series
sampled at a 15-minute time step, collected at the Seine aval (SIAAP )
treatment plant, including pH, temperature, conductivity, and total
suspended solids, as well as exogenous variables related to
precipitation and measurements from an upstream plant. The objective is
to forecast wastewater quality at the native 15-minute resolution over
96 consecutive time steps, i.e., the full sequence of the next 24 hours.
A multivariate Long Short-Term Memory (LSTM) recurrent neural network is
implemented on these 15-minute multivariate series to capture complex
temporal dependencies and nonlinear patterns in the data. The model is
trained on one year of data and validated on four months of data (one
per season), and is compared with a persistence model and SARIMA models.
The evaluation, based on the mean absolute error (MAE) and the mean
absolute percentage error (MAPE) computed over the 96 forecast steps,
shows that the LSTM model achieves lower errors than the persistence
model and the SARIMA models on the considered test day, which was
selected because it exhibits a strong variation with respect to the
previous day. All results of this work can be reproduced with the code
available in the public repository
<https://github.com/innocentiasossou/Multivariate-LSTM-Modeling-for-Wastewater-Quality-Prediction>.
To the best of our knowledge, this is the first application of
multivariate LSTM models to wastewater quality forecasting using
high-frequency data over a 24-hour horizon (96 time steps of 15
minutes).
