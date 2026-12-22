# Sourced from https://www.geeksforgeeks.org/python/blackjack-console-game-using-python/

import random

card_categories = ['♥', '♦', '♣', '♠']
cards_list = ['Ace', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'Jack', 'Queen', 'King']
deck = [(card, category) for category in card_categories for card in cards_list]

def card_value(card):
    if card[0] in ['Jack', 'Queen', 'King']:
        return 10
    elif card[0] == 'Ace':
        return 11
    else:
        return int(card[0])

wins = losses = ties = 0

while True:
    deck = [(card, category) for category in card_categories for card in cards_list]
    random.shuffle(deck)

    player_card = [deck.pop(), deck.pop()]
    dealer_card = [deck.pop(), deck.pop()]
    player_score = sum(card_value(card) for card in player_card)

    print("\n--- New hand ---")

    while player_score <= 21:
        print("Cards Player Has:", player_card)
        print("Score Of The Player:", player_score)
        print("Dealer's Visible Card:", dealer_card[0])

        choice = input(
            'What do you want? ["hit" to request another card, "stay" to stop]: '
        ).lower()

        if choice == "hit":
            if not deck:
                print("No cards left in the deck.")
                break
            player_card.append(deck.pop())
            player_score = sum(card_value(card) for card in player_card)
        elif choice == "stay":
            break
        else:
            print("Invalid choice. Please try again.")

    if player_score > 21:
        print("Player busts. Dealer wins.")
        losses += 1
    else:
        dealer_score = sum(card_value(card) for card in dealer_card)
        while dealer_score < 17 and deck:
            dealer_card.append(deck.pop())
            dealer_score = sum(card_value(card) for card in dealer_card)

        print("Dealer reveals cards:", dealer_card)
        print("Dealer's Score:", dealer_score)

        if dealer_score > 21:
            print("Dealer busts. Player wins.")
            wins += 1
        elif player_score > dealer_score:
            print("Player wins.")
            wins += 1
        elif dealer_score > player_score:
            print("Dealer wins.")
            losses += 1
        else:
            print("It's a tie.")
            ties += 1

    print(f"Record: {wins} wins, {losses} losses, {ties} ties")

    if input("Play another hand? [y/n]: ").lower() != "y":
        break