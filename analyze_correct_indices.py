import json, sys
budget = 10000
correct = json.load(open("correct_indices.json")).get("correct_indices", {})
counts = [len(correct.get(l, [])) for l in ["en", "hindi", "bengali", "kannada", "tamil"]]
total = sum(counts)

scaled = [int(c) for c in counts]
# for i in range(budget - sum(scaled)): 
#     scaled[i] += 1
print(",".join(map(str, scaled)))