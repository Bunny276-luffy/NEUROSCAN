"""Federated learning server stub (Flower optional)."""
def start_server(num_rounds=3):
    try:
        import flwr
        return "flower available"
    except Exception:
        return "flower not installed; running in stub mode"