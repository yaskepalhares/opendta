* %% Generate a small dataset
clear
set obs 5
generate x = _n
generate y = x^2
local predictor x

* %% Use the previous cell's local macro
summarize `predictor'

* %% Check the mean, then fit a model
display r(mean)
regress y x

* %% Inline figure
display "Before graph"
scatter y x
display "After graph"
