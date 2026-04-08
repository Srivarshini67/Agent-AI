import logging

logger = logging.getLogger(__name__)

class Optimizer:
    def __init__(self, config: dict):
        self.config = config.get("optimizer", {})
        self.buy_threshold = self.config.get("ri_buy_threshold_utilization", 80.0)
        self.sell_threshold = self.config.get("sp_sell_threshold_utilization", 40.0)
        
        # State: track how many RIs/SPs we currently hold
        self.current_ris = 0

    def evaluate_commitments(self, sustained_utilization: float, current_instances: int):
        """
        Decides whether to buy or sell Reserved Instances.
        """
        decisions_made = []

        # If utilization has been high, check if we have enough RIs for the baseline
        if sustained_utilization >= self.buy_threshold:
            # Simple heuristic: we want at least 50% of current instances on RI
            target_ris = int(current_instances * 0.5)
            if self.current_ris < target_ris:
                buy_amount = target_ris - self.current_ris
                self.current_ris += buy_amount
                decision = f"Purchased {buy_amount} new Reserved Instances. Total RIs: {self.current_ris}"
                logger.info(decision)
                decisions_made.append(decision)

        # If utilization is low, we might be wasting RIs
        elif sustained_utilization <= self.sell_threshold:
            # Try to shed some RIs to avoid waste
            if self.current_ris > 0:
                # Sell off half of the current RIs
                sell_amount = max(1, int(self.current_ris * 0.5))
                self.current_ris -= sell_amount
                decision = f"Sold/Released {sell_amount} underutilized Reserved Instances. Total RIs: {self.current_ris}"
                logger.info(decision)
                decisions_made.append(decision)
                
        if not decisions_made:
            logger.info("Optimizer: No RI/SP action required based on current utilization.")
            
        return decisions_made

