# Main - the one command that trains any model of the project
#
# How to run (from the project folder):
#     python main.py --model tfidf --search none      (one run with the settings in config.py)
#     python main.py --model roberta --search tpe     (hyperparameter search, needs a GPU)
#     python main.py --help                           (all options)

from classification_model import main


if __name__ == '__main__':
    main()
