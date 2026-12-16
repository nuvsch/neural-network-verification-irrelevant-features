import torch 
import numpy 
import os
import csv
os.makedirs("models",exist_ok=True)
os.makedirs("results", exist_ok=True)

class drone_nn(torch.nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_size,8),
            torch.nn.ReLU(),
            torch.nn.Linear(8,8),
            torch.nn.ReLU(),
            torch.nn.Linear(8,1)
        )
    def forward(self, x):
        return self.network(x)

with open("results/testing_results.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Irrelevant features","Seed","Training Loss","Total test","Violation Count","Violation rate",])

    for irrelavant_feature in [30,15,7,3,1,0]:

        numpy.random.seed(42)
        training_samples = 5000
        distance = numpy.random.uniform(0,5,training_samples)
        distance_normalise = (distance/2.5)-1
        features = {
            f"feature{i}": numpy.random.uniform(-1,1,training_samples)
            for i in range(1, irrelavant_feature+1)}
        X = torch.tensor(numpy.column_stack([distance_normalise, *features.values()]),
            dtype=torch.float32)
        y = (distance_normalise>=-0.2).astype(numpy.float32)
        y = torch.tensor(y, dtype=torch.float32).reshape(-1,1)
        y_train = 2*y-1
        numpy.random.seed(123)
        test_samples = 100000
        test_distance = numpy.random.uniform(0,2,test_samples)
        test_distance_normalise = (test_distance/2.5)-1
        test_features = {
            f"feature{i}": numpy.random.uniform(-1,1,test_samples)
            for i in range(1, irrelavant_feature+1)}
        test_X = torch.tensor(numpy.column_stack([test_distance_normalise, *test_features.values()]),dtype=torch.float32)
        training_seeds = [42,43,44,45,46]
        violation_rates = []
        print(f"\nIrrelevant Features: {irrelavant_feature}")

        for seed in training_seeds:
            torch.manual_seed(seed)
            input_size = 1+irrelavant_feature
            model = drone_nn(input_size)
            criterion = torch.nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(),lr=0.01)
            epochs = 300
            for epoch in range(epochs):
                optimizer.zero_grad()
                predictions = model(X)
                loss = criterion(predictions,y_train)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                test_predictions = model(test_X)
            unsafe_predictions = (test_predictions>=0).sum().item()
            total_tests = len(test_X)
            violation_rate = unsafe_predictions/total_tests*100
            violation_rates.append(violation_rate)
            base_name = f"models/drone_feature{irrelavant_feature}_seed{seed}"
            model.eval()
            example_input = torch.randn(1,input_size)
            torch.onnx.export(model,example_input,f"{base_name}.onnx",input_names=["input"],output_names=["output"],opset_version=18,dynamo=True)
            mean_violation = numpy.mean(violation_rates)
            median_violation = numpy.median(violation_rates)
            std_violation = numpy.std(violation_rates)
            writer.writerow([irrelavant_feature,seed,round(loss.item(), 4),total_tests,unsafe_predictions,round(violation_rate, 4),])
            print(f"Seed: {seed} | Loss: {loss.item():.4f} | Unsafe: {unsafe_predictions}/{total_tests} | Violation Rate: {violation_rate:.4f}%")
            print(f"Mean: {mean_violation:.4f}% | Median: {median_violation:.4f}% | Std: {std_violation:.4f}%")