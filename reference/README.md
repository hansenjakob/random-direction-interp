# Reference data

`goodfire_neuron_gallery.json`: the identities of the 1,000 neurons in the gallery of
Goodfire's [Neural Networks are Already Clean](https://already-clean.goodfire.com):
500 from Qwen3-32B (`k: "d"`, layer `L`, neuron `N`) and 500 from Qwen3.6-35B-A3B
(`k: "m"`, layer `L`, expert `E`, neuron `N`). Only ids are kept here; the gallery's
titles, descriptions and scores are on Goodfire's site. The code uses the Qwen3-32B
layer and neuron indices to build the gallery-neuron condition (`A_ref`).
