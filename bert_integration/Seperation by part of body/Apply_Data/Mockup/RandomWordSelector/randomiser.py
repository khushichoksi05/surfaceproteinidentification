import random
import pandas as pd

file = pd.read_excel("random_selector.xlsx")
proteins = file["Protein Names"].tolist()


# Randomly select 481 unique words
selected_words = random.sample(proteins, 481)

# Print or process the selected words
selected_words = pd.DataFrame(selected_words, columns=["Selected Proteins"])
selected_words.to_csv("chosen_proteins.csv")