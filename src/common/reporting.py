"""Terminal replacement for notebook display()."""
def display(value):
    print(value.to_string(index=False) if hasattr(value, "to_string") else value)
