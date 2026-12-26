from setup.parse_input import parse_input
from setup.orchestrator import orchestrator

if __name__ == '__main__':
    args = parse_input()
    orchestrator(vars(args))


    # What's left to finish training?

    # Fix latency
    # Check that the preprocessing values are right
    # Implement eval model


    # Orchestrator (DONE)
    # Implement updating state (DONE)
    # Add model checkpoint, save model state (DONE)
    # Load latest model for resume (DONE)
    # Use WTA settings
    # Seed WTA tie-breaking
    # Fix test_loader

    # Add nicely formatted prints during training (DONE)







