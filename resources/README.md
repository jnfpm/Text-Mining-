# Language resources for the sentiment notebook

This folder supplies the English Punkt tokenizer tables and WordNet dictionary used by TextBlob inside NRCLex. It makes the sentiment notebook runnable after installing the Python requirements, without an additional NLTK download. These are language resources, not the song datasets or trained genre classifiers.

The Punkt resource is distributed by NLTK; its original README is included in `nltk_data/tokenizers/punkt_tab/README`. The WordNet archive contains its original license and README. NRCLex and VADER supply their own lexicons through the installed Python packages.

The classifier does not use WordNet, lemmatization, or sentiment scores. These resources are used only for the separate sentiment analysis.
