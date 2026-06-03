import argparse, yaml, torch, time

def check_gpu():
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        return True
    print("WARNING: No GPU, using CPU")
    return False

def load_config(path):
    with open(path) as f: return yaml.safe_load(f)

def train_model(model, loader, config, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get('lr', 0.001))
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for epoch in range(config.get('epochs', 10)):
        total_loss, correct, total = 0, 0, 0
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        print(f"Epoch {epoch+1}: loss={total_loss/len(loader):.4f}, acc={100.*correct/total:.1f}%")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    args = p.parse_args()
    config = load_config(args.config)
    device = 'cuda' if check_gpu() else 'cpu'
    print(f"Pipeline: {config.get('model', 'resnet18')}")
    # TODO: load dataset, create model, train, export

if __name__ == "__main__": main()
