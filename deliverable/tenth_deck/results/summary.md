# The tenth deck: scores

Made by `analyze.py summary`. Mean of 10 seeds. Old decks: stored scores of the paper, each with its family left out of training. `8 decks` = main test, trained on the 8 old decks outside the combo family. `9 decks` = trained on all nine.

## T1, main test: accuracy, all features, scaled by deck

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| N=1 | 0.540 | 0.545 | 0.532 | 0.459 | 0.585 | 4 of 10 |
| N=5 | 0.797 | 0.802 |  |  |  |  |
| N=10 | 0.879 | 0.891 | 0.865 | 0.744 | 0.921 | 5 of 10 |
| N=25 | 0.956 | 0.964 | 0.944 | 0.832 | 0.985 | 6 of 10 |
| N=50 | 0.985 | 0.983 | 0.971 | 0.857 | 0.999 | 6 of 10 |

## T1, main test: accuracy, raw features, scaled by deck

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| N=1 | 0.434 | 0.438 | 0.450 | 0.406 | 0.510 | 9 of 10 |
| N=5 | 0.686 | 0.693 |  |  |  |  |
| N=10 | 0.798 | 0.793 | 0.762 | 0.651 | 0.839 | 3 of 10 |
| N=25 | 0.900 | 0.908 | 0.861 | 0.717 | 0.911 | 3 of 10 |
| N=50 | 0.947 | 0.948 | 0.911 | 0.767 | 0.963 | 3 of 10 |

N=5 has no stored score by deck.

## T2, uneven styles, N=10: no fix

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| equal, 900 | 0.878 | 0.889 | 0.863 | 0.747 | 0.920 | 5 of 10 |
| one style 40% | 0.832 | 0.839 | 0.805 | 0.695 | 0.855 | 4 of 10 |
| one style 60% | 0.692 | 0.696 | 0.680 | 0.601 | 0.726 | 4 of 10 |
| one style 80% | 0.574 | 0.573 | 0.560 | 0.525 | 0.590 | 5 of 10 |
| random mix | 0.756 | 0.761 | 0.732 | 0.646 | 0.763 | 3 of 10 |
| 4 styles | 0.802 | 0.806 | 0.774 | 0.661 | 0.829 | 3 of 10 |
| 3 styles | 0.673 | 0.679 | 0.654 | 0.553 | 0.696 | 4 of 10 |
| 2 styles | 0.470 | 0.472 | 0.486 | 0.408 | 0.551 | 7 of 10 |
| 1 style | 0.195 | 0.193 | 0.197 | 0.192 | 0.207 | 6 of 10 |

## T2, uneven styles, N=10: strong fix

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| equal, 900 | 0.839 | 0.851 | 0.797 | 0.685 | 0.919 | 4 of 10 |
| one style 40% | 0.839 | 0.845 | 0.792 | 0.674 | 0.915 | 4 of 10 |
| one style 60% | 0.843 | 0.844 | 0.785 | 0.669 | 0.909 | 3 of 10 |
| one style 80% | 0.852 | 0.848 | 0.762 | 0.655 | 0.898 | 2 of 10 |
| random mix | 0.824 | 0.829 | 0.787 | 0.674 | 0.910 | 4 of 10 |
| 4 styles | 0.827 | 0.838 | 0.783 | 0.670 | 0.909 | 4 of 10 |
| 3 styles | 0.805 | 0.825 | 0.764 | 0.651 | 0.898 | 4 of 10 |
| 2 styles | 0.798 | 0.823 | 0.714 | 0.620 | 0.805 | 3 of 10 |
| 1 style | 0.646 | 0.621 | 0.507 | 0.208 | 0.756 | 4 of 10 |

## T2, uneven styles, N=10: careful fix

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| equal, 900 | 0.865 | 0.862 | 0.861 | 0.753 | 0.919 | 6 of 10 |
| one style 40% | 0.840 | 0.841 | 0.829 | 0.723 | 0.880 | 5 of 10 |
| one style 60% | 0.739 | 0.785 | 0.748 | 0.656 | 0.827 | 5 of 10 |
| one style 80% | 0.625 | 0.701 | 0.655 | 0.595 | 0.797 | 8 of 10 |
| random mix | 0.786 | 0.810 | 0.783 | 0.687 | 0.821 | 6 of 10 |
| 4 styles | 0.812 | 0.820 | 0.806 | 0.697 | 0.862 | 5 of 10 |
| 3 styles | 0.720 | 0.756 | 0.717 | 0.613 | 0.762 | 7 of 10 |
| 2 styles | 0.553 | 0.639 | 0.582 | 0.496 | 0.633 | 8 of 10 |
| 1 style | 0.259 | 0.364 | 0.295 | 0.201 | 0.394 | 9 of 10 |

## T2, uneven styles, N=10: no scaling

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| equal, 900 | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| one style 40% | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| one style 60% | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| one style 80% | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| random mix | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| 4 styles | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| 3 styles | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| 2 styles | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |
| 1 style | 0.738 | 0.747 | 0.662 | 0.502 | 0.843 | 3 of 10 |

## T3, share of runs with the right number of styles: grouping, no labels

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| 18 players per style, N=10 | 0.880 | 0.880 | 0.584 | 0.380 | 0.780 | 1 of 10 |
| 18 players per style, N=25 | 0.960 | 0.960 | 0.933 | 0.820 | 1.000 | 4 of 10 |
| 18 players per style, N=50 | 0.980 | 0.980 | 0.962 | 0.900 | 1.000 | 2 of 10 |
| all games, N=10 | 0.980 | 0.980 | 0.898 | 0.640 | 1.000 | 3 of 10 |
| all games, N=25 | 1.000 | 1.000 | 0.967 | 0.920 | 1.000 | 1 of 10 |
| all games, N=50 | 0.980 | 0.980 | 0.962 | 0.900 | 1.000 | 2 of 10 |

## T3, ARI, all 5 styles present: grouping, no labels

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| 18 players per style, N=10 | 0.738 | 0.738 | 0.673 | 0.505 | 0.854 | 4 of 10 |
| 18 players per style, N=25 | 1.000 | 1.000 | 0.952 | 0.828 | 0.994 | 1 of 10 |
| 18 players per style, N=50 | 1.000 | 1.000 | 0.995 | 0.983 | 1.000 | 1 of 10 |
| all games, N=10 | 0.949 | 0.949 | 0.817 | 0.695 | 0.926 | 1 of 10 |
| all games, N=25 | 1.000 | 1.000 | 0.971 | 0.919 | 0.997 | 1 of 10 |
| all games, N=50 | 1.000 | 1.000 | 0.995 | 0.983 | 1.000 | 1 of 10 |

## T3, ARI, all 5 styles present: trained classifier

| | new deck (8 decks) | new deck (9 decks) | old decks, mean | lowest | highest | new deck's place |
|---|---|---|---|---|---|---|
| 18 players per style, N=10 | 0.781 | 0.781 | 0.718 | 0.507 | 0.831 | 4 of 10 |
| 18 players per style, N=25 | 0.920 | 0.926 | 0.872 | 0.657 | 0.958 | 4 of 10 |
| 18 players per style, N=50 | 0.972 | 0.975 | 0.939 | 0.729 | 0.997 | 5 of 10 |
| all games, N=10 | 0.756 | 0.763 | 0.710 | 0.520 | 0.816 | 4 of 10 |
| all games, N=25 | 0.933 | 0.936 | 0.872 | 0.660 | 0.963 | 3 of 10 |
| all games, N=50 | 0.972 | 0.975 | 0.939 | 0.729 | 0.997 | 5 of 10 |
