import pandas as pd

# Original sample input
original = {
    "url_length": 45,
    "has_https": 1,
    "has_at_symbol": 0,
    "num_subdomains": 1,
    "has_suspicious_word": 0
}

# Modified input for demonstration
modified = original.copy()
modified["url_length"] = 120
modified["num_subdomains"] = 4
modified["has_suspicious_word"] = 1

print("Original Input:")
print(pd.DataFrame([original]))

print("\nModified Input:")
print(pd.DataFrame([modified]))

print("\nDemonstration:")
print("Input features have been changed.")
print("A machine learning model may produce a different prediction.")
print("This is a safe, simulated demonstration.")