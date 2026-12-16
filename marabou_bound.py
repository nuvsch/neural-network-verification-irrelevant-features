from maraboupy import Marabou
from maraboupy import MarabouCore
import csv
import math
import time
import os
import inspect
os.makedirs("results", exist_ok=True)

repeatition=10
irrelavant=[30,15,7,3,1,0]
seeds=[42,43,44,45,46]
strategies=["none","sbt","deeppoly"]

with open("results/marabou_bound_analysis_results.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Irrelevant features","Seed","Strategy","Repeatition","Lower bound","Upper bound","Width","Runtime",])
    for fea in irrelavant:
        for s in seeds:
            model_path = f"models/drone_feature{fea}_seed{s}.onnx"
            for strat in strategies:
                for rep in range(repeatition):
                    network = Marabou.read_onnx(model_path)
                    input_var = network.inputVars[0].flatten().tolist()
                    output_var = int(network.outputVars[0].flatten()[0])
                    network.setLowerBound(input_var[0], -1.0)
                    network.setUpperBound(input_var[0], -0.2)
                    for vars in input_var[1:]:
                        network.setLowerBound(vars, -1.0)
                        network.setUpperBound(vars, 1.0)
                        #print(inspect.getsource(Marabou.createOptions))
                    options = Marabou.createOptions(verbosity=0,tighteningStrategy=strat)
                    try:
                        ipq = network.getInputQuery()
                        start_time = time.perf_counter()
                        MarabouCore.calculateBounds(ipq, options, "")
                        runtime = time.perf_counter() - start_time
                        lb = ipq.getLowerBound(output_var)
                        ub = ipq.getUpperBound(output_var)
                        width = ub-lb
                    except Exception as e:
                        runtime = float("nan")
                        lb = float("nan")
                        ub = float("nan")
                        width = float("nan")

                    writer.writerow([fea,s,strat,rep+1,f"{lb:.6f}",f"{ub:.6f}",f"{width:.6f}",f"{runtime:.6f}",])
                    print(f"Features: {fea:2d} | Seed: {s} | {strat:8s} | Rep: {rep+1:2d} | "f"[{lb:.4f}, {ub:.4f}] | Width: {width:.4f} | "f"Time: {runtime:.5f}s ")

#network = Marabou.read_onnx("models/drone_feature0_seed42.onnx")
#onnx.checker.check_model("models/drone_feature0_seed42.onnx")
#model = onnx.load("models/drone_feature0_seed42.onnx")
#print(model.opset_import)
#print(model.ir_version)