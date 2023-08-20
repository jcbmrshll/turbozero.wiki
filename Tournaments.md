




# Tournament Parameters
* `n_games`: number of games to play between each competitor in the tournament
* `n_tournaments`: number of times to simulate the tournament (as Elo scores can greatly vary depending on game simulation order)
* `tournament_name`: name assigned to results file
* `competitors`: list of competitor objects of the format:
  * `name`: unique identifier assigned to competitor
  * `algo_config`: evaluator configuration
  * [when applicable] `checkpoint`: path to checkpoint file to load the competitor's model from, when applicable

# Example Configurations
* [Simple Othello Tournament](https://github.com/lowrollr/turbozero/blob/main/example_configs/othello_tournament.yaml)
