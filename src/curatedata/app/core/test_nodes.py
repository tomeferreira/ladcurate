

from src.curatedata.app.core.federated_sim import CentralNode
from src.curatedata.loggers.loggers import RunLogger


def main():

    central_node = CentralNode()

    central_node.state["dataset_name"] = "Example Dataset"
    central_node.state["context"] = "This is an example dataset for testing the federated simulation."

    print(central_node.state)

    central_node.add_regional_node()
    central_node.add_regional_node()

    for regional_node in central_node.get_regional_nodes():
        regional_node.set_name(input(f"Enter name for {regional_node.name}: "))
        regional_node.add_local_node()
        regional_node.add_local_node()
        for local_node in regional_node.get_local_nodes():
            local_node.set_name(input(f"Enter name for {local_node.name} in {regional_node.name}: "))
        print(f"{regional_node.name} has the following local nodes:")
        for local_node in regional_node.get_local_nodes():
            print(f" - {local_node.name}")
    print("Central node has the following regional nodes:")
    for regional_node in central_node.get_regional_nodes():
        print(f" - {regional_node.name}")

    return 0

if __name__ == "__main__":
    main()
