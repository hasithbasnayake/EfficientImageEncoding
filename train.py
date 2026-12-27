from setup.parse_input import parse_input
from setup.orchestrator import orchestrator

if __name__ == '__main__':
    args = parse_input()
    orchestrator(vars(args))


    # What's left to finish training?

    # Fix latency
    # Check that the preprocessing values are right
    # Implement eval model






