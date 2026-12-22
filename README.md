# blackjack rl bot
## FP1
For my final project I will be creating a representation of the game called "Chutes and ladders" using the pygame library for python. After creating this representation I will attempt to train, through the use of reinforcement learing, a bot that is capable of playing the game, at a human level, against a human or another bot. After the training of the bot I plan on creating a visual representation of the game that would allow for a human to either play against the bot or watch the bot play against another bot.
For my minimal coding milestone I plan to at least have the representation of the game, that the bot can train on, completed. 
My first experiment after completing this representation will be seeing how long it takes for the bot to at the very lease be able to finish a game.

## FP 2
In the time between FP1 and FP2 I have come to the understanding that I knew less about chutes and ladders then I originally thought and have pivoted to a more stimulating game: Blackjack (who doesn't love gambling). I feel there is more strategy for the bot to learn as it goes through the motions of the game.

So far I have completed the actual game with some help from AI when i've gotten stuck and it is now playable for a human. Now comes what I think will be the hardest part: making the bot. I don't really know where or how to start this part so I will propably be taking lessons from some forum threads or claude to see how to go about this. 

As far as experiments go I haven't completed any besides playing about 20 hands of the completed game but hopefully I will have trained the bot to be a blackjack master by Saturday night and maybe if I can also figure it out I'll make the current game keep a "real" deck of cards and I'll try and get the bot to learn how to count cards (cheat). Also not entirely sure what that would look like but that is for the future.

As for the poster and and written report I should have that done by Tuesday, if not sooner if I don't choose to pursue the counting cards idea. 


python -m unittest discover -s tests -p "test_botv5.py"
python -m botv5.train_q_learning --episodes 100000 --evaluation-shoes 1000 --max-bet 4
