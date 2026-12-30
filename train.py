from cli.parse_input import parse_input
from cli.orchestrator import orchestrator

if __name__ == '__main__':
    args = parse_input()
    orchestrator(vars(args))



