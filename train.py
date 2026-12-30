from cli.parse_input import parse_input
from cli.orchestrator import orchestrator

if __name__ == '__main__':
    args = parse_input()
    orchestrator(vars(args))


    # What's left to finish training?

    # Implement eval model






