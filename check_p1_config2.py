import yaml

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

vd_cfg = config.get('violence_detection', {})

print("=== Full violence_detection section ===")
print(vd_cfg)

print()
print("=== p1_slowfast sub-section specifically ===")
print(vd_cfg.get('p1_slowfast'))

print()
print("=== Script finished ===")