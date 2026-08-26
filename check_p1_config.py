import yaml

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("=== p1_slowfast config ===")
print(config.get('p1_slowfast'))

print()
print("=== Full config keys (top level) ===")
print(list(config.keys()))

print()
print("=== Script finished ===")