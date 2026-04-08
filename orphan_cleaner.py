import logging
import random

logger = logging.getLogger(__name__)

class OrphanCleaner:
    def __init__(self, config: dict):
        self.config = config.get("orphan_cleaner", {})
        self.unused_days_threshold = self.config.get("unused_days_threshold", 5)

        # Simulate cloud state: a dict of resources and days since they were last used
        # We will add some fake resources to simulate an environment.
        self.mock_resources = [
            {"id": "vol-01a2b", "type": "EBS", "days_unused": random.randint(0, 10)},
            {"id": "vol-0xyz9", "type": "EBS", "days_unused": random.randint(0, 10)},
            {"id": "elb-prod-01", "type": "ALB", "days_unused": random.randint(0, 10)},
            {"id": "eip-192-168", "type": "EIP", "days_unused": random.randint(0, 10)}
        ]

    def detect_and_clean(self):
        """
        Scans for unused simulated resources and cleans them up.
        """
        logger.info("Scanning for orphan resources...")
        cleaned_resources = []
        
        # Advance time for simulation
        for res in self.mock_resources:
            res["days_unused"] += 1
            
        remaining_resources = []
        
        for res in self.mock_resources:
            if res["days_unused"] >= self.unused_days_threshold:
                logger.info(f"Detected orphan resource: {res['id']} ({res['type']}) - unused for {res['days_unused']} days. Cleaning...")
                cleaned_resources.append(res['id'])
            else:
                remaining_resources.append(res)
                
        self.mock_resources = remaining_resources
        
        # Periodically spawn new "unused" resources for the simulation loop
        if random.random() < 0.2:
            new_id = f"vol-{random.randint(1000, 9999)}"
            logger.info(f"Simulation: A new unattached volume {new_id} was detected in the environment.")
            self.mock_resources.append({"id": new_id, "type": "EBS", "days_unused": 0})

        return cleaned_resources

