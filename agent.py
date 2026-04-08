import time
import json
import logging
import random
import datetime
import pandas as pd
from collections import deque

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("finops_agent.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("FinOpsAgent")

from forecasting import ForecastingEngine
from optimizer import Optimizer
from orphan_cleaner import OrphanCleaner

class FinOpsAgent:
    def __init__(self, config_path: str = "config.json"):
        logger.info("Initializing FinOps Agent...")
        try:
            with open(config_path, "r") as f:
                self.config = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load config: {e}. Using defaults.")
            self.config = {}

        # Modules
        self.forecasting = ForecastingEngine()
        self.optimizer = Optimizer(self.config)
        self.orphan_cleaner = OrphanCleaner(self.config)
        
        # State & Memory
        self.current_instances = self.config.get("scaling", {}).get("min_instances", 2)
        self.max_instances = self.config.get("scaling", {}).get("max_instances", 50)
        self.historical_data = deque(maxlen=200) # Keep last 200 data points in memory
        self.action_memory = [] # Store past decisions
        
        # Simulation parameters
        self.current_time = datetime.datetime.now()
        self.base_workload = 50.0 # Starts at 50% CPU

    def _simulate_observe(self):
        """
        Step 1: Observe
        Fetch current metrics. For this simulation, we generate realistic random workload.
        """
        logger.info("--- Step 1: Observe ---")
        # Add random walk to workload
        change = random.uniform(-15.0, 15.0)
        self.base_workload = max(5.0, min(95.0, self.base_workload + change))
        
        # Record data for Prophet/Forecasting
        self.current_time += datetime.timedelta(seconds=1)
        self.historical_data.append({
            'ds': self.current_time,
            'y': self.base_workload
        })
        logger.info(f"Current simulated workload (CPU utilization): {self.base_workload:.2f}%")

    def _analyze(self):
        """
        Step 2: Analyze
        Use ML to predict future workload based on observed patterns.
        """
        logger.info("--- Step 2: Analyze ---")
        df = pd.DataFrame(list(self.historical_data))
        predicted_workload = self.forecasting.predict_next_workload(df)
        logger.info(f"Predicted workload for next cycle: {predicted_workload:.2f}%")
        return predicted_workload

    def _decide_and_act_scaling(self, predicted_workload: float):
        """
        Step 3 & 4: Decide and Act (Scaling)
        """
        logger.info("--- Step 3 & 4: Decide & Act (Scaling) ---")
        scale_config = self.config.get("scaling", {})
        scale_up_thresh = scale_config.get("scale_up_threshold_cpu", 70.0)
        scale_down_thresh = scale_config.get("scale_down_threshold_cpu", 30.0)
        min_instances = scale_config.get("min_instances", 2)

        decision = None
        if predicted_workload > scale_up_thresh and self.current_instances < self.max_instances:
            self.current_instances += 1
            decision = f"Scale UP triggered. Instances increased to {self.current_instances}. (Reason: Predicted load > {scale_up_thresh}%)"
            logger.info(decision)
        elif predicted_workload < scale_down_thresh and self.current_instances > min_instances:
            self.current_instances -= 1
            decision = f"Scale DOWN triggered. Instances decreased to {self.current_instances}. (Reason: Predicted load < {scale_down_thresh}%)"
            logger.info(decision)
        else:
            logger.info(f"No scaling action needed. Current instances: {self.current_instances}.")

        if decision:
            self.action_memory.append({"time": self.current_time, "action": decision})

    def _decide_and_act_optimization(self, current_utilization: float):
        """
        Step 3 & 4: Decide and Act (Cost Optimization)
        Evaluate Reserved Instances / Savings Plans and Orphan Cleanups.
        """
        logger.info("--- Step 3 & 4: Decide & Act (Cost Optimization) ---")
        # 1. RI Optimizer
        optim_decisions = self.optimizer.evaluate_commitments(current_utilization, self.current_instances)
        for dec in optim_decisions:
            self.action_memory.append({"time": self.current_time, "action": dec})
            
        # 2. Orphan Cleaner
        cleaned = self.orphan_cleaner.detect_and_clean()
        if cleaned:
            decision = f"Cleaned up {len(cleaned)} orphan resources: {cleaned}"
            self.action_memory.append({"time": self.current_time, "action": decision})

    def _learn(self):
        """
        Step 5: Learn
        Review past actions for future adjustments (Simplified for this simulation).
        """
        logger.info("--- Step 5: Learn ---")
        recent_actions = self.action_memory[-5:] if len(self.action_memory) > 0 else []
        logger.info(f"Agent Memory Summary: {len(self.action_memory)} total actions taken historically.")
        # In a full system, you would backtest predicted vs actual here and tune model params.

    def run(self):
        """
        Main autonomous loop.
        """
        logger.info("Starting Autonomous FinOps Agent Daemon Loop...")
        sleep_interval = self.config.get("agent", {}).get("sleep_interval_seconds", 3)
        
        cycle = 1
        try:
            while True:
                logger.info(f"=== Starting Cycle {cycle} ===")
                
                self._simulate_observe()
                predicted_workload = self._analyze()
                self._decide_and_act_scaling(predicted_workload)
                self._decide_and_act_optimization(predicted_workload)
                self._learn()
                
                logger.info(f"=== Cycle {cycle} Complete. Sleeping for {sleep_interval} seconds. ===\n")
                time.sleep(sleep_interval)
                cycle += 1
                
        except KeyboardInterrupt:
            logger.info("\nAgent terminated by user. Shutting down gracefully.")
            logger.info("Final State:")
            logger.info(f"Total instances: {self.current_instances}")
            logger.info(f"Total actions taken: {len(self.action_memory)}")

if __name__ == "__main__":
    agent = FinOpsAgent()
    agent.run()
