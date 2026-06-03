#!/usr/bin/env python3
"""ROCm graph compiler optimizations for LLMs."""
import torch
import time

class ROCmGraphCompiler:
    def __init__(self):
        self.graphs = {}
    
    def capture_graph(self, model, sample_input, name="default"):
        print(f"Capturing CUDA graph: {name}")
        model.eval()
        
        with torch.no_grad():
            # Warmup
            for _ in range(3):
                model(sample_input)
            
            # Capture
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = model(sample_input)
        
        self.graphs[name] = {"graph": graph, "output": output, "model": model}
        print(f"Graph captured: {name}")
        return graph
    
    def replay(self, name, new_input=None):
        if name not in self.graphs:
            raise ValueError(f"Graph {name} not found")
        
        entry = self.graphs[name]
        if new_input is not None:
            entry["output"].copy_(new_input)
        
        entry["graph"].replay()
        return entry["output"]
    
    def benchmark(self, name, iterations=100):
        start = time.time()
        for _ in range(iterations):
            self.replay(name)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        print(f"Benchmark {name}: {iterations/elapsed:.1f} it/s ({elapsed/iterations*1000:.2f} ms/iter)")

if __name__ == "__main__":
    compiler = ROCmGraphCompiler()
    model = torch.nn.Linear(4096, 4096).cuda().half()
    sample = torch.randn(1, 4096).cuda().half()
    compiler.capture_graph(model, sample, "linear_4k")
    compiler.benchmark("linear_4k")
