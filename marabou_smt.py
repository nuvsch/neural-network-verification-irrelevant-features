from maraboupy import Marabou
from maraboupy import MarabouCore
import csv
import time
import os
import inspect
os.makedirs("results", exist_ok=True)

repeatition= 10
irrelavant=[30,15,7,3,1,0]
seeds=[42,43,44,45,46]
strategies=["none","sbt","deeppoly"]
properties = [
    ("unsafe_zone", -1.0, -0.2, 0.0, None),
    ("safe_zone", 0.2, 1.0, None, 0.0),
]
with open("results/marabou_smt_results.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Irrelevant features","Seed","Strategy","Property","Status","Visited States","Case Split","Main loop iteration","Repetition","Runtime",])
    for fea in irrelavant:
        for s in seeds:
            model_path = f"models/drone_feature{fea}_seed{s}.onnx"
            for prop_id, low_dist, high_dist, low_out, high_out in properties:
                for strat in strategies:
                    for rep in range(1,repeatition+1):
                        network = Marabou.read_onnx(model_path)
                        input_var = network.inputVars[0].flatten().tolist()
                        output_var = int(network.outputVars[0].flatten()[0])
                        network.setLowerBound(input_var[0], low_dist)
                        network.setUpperBound(input_var[0], high_dist)
                        for vars in input_var[1:]:
                            network.setLowerBound(vars, -1.0)
                            network.setUpperBound(vars, 1.0)
                        if low_out is not None:
                            network.setLowerBound(output_var, low_out)
                        if high_out is not None:
                            network.setUpperBound(output_var, high_out)
                        #print(inspect.getsource(Marabou.createOptions))
                        options = Marabou.createOptions(numWorkers=1,verbosity=0,tighteningStrategy=strat)
                        start_time = time.perf_counter()
                        exit_code, _, stats = network.solve(options=options, verbose=False)
                        runtime = time.perf_counter() - start_time
                        status = exit_code.upper()
                        visited = stats.getUnsignedAttribute(MarabouCore.StatisticsUnsignedAttribute.NUM_VISITED_TREE_STATES) if stats else ""
                        split = stats.getUnsignedAttribute(MarabouCore.StatisticsUnsignedAttribute.NUM_SPLITS) if stats else ""
                        iteration = stats.getLongAttribute(MarabouCore.StatisticsLongAttribute.NUM_MAIN_LOOP_ITERATIONS) if stats else ""
                        writer.writerow([fea,s,strat,prop_id,status,visited,split,iteration,rep,f"{runtime:.6f}"])
                        csvfile.flush()
                        print(f"Features: {fea:2d} | Seed: {s} | {strat:8s} | {prop_id:14s} | {status:7s} | States:{visited} | Splits:{split} | Iteration:{iteration} | Repeatition:{rep} | Time:{runtime:.4f}s")

#network = Marabou.read_onnx("models/drone_feature0_seed42.onnx")
#onnx.checker.check_model("models/drone_feature0_seed42.onnx")
#model = onnx.load("models/drone_feature0_seed42.onnx")
#print(model.opset_import)
#print(model.ir_version)