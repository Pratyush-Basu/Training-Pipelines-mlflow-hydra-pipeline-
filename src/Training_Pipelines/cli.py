"""Console script for Training_Pipelines."""

import typer
from rich.console import Console

from Training_Pipelines import utils

app = typer.Typer()
console = Console()


@app.command()
def main():
    """Console script for Training_Pipelines."""
    console.print("Replace this message by putting your code into "
               "Training_Pipelines.cli.main")
    console.print("See Typer documentation at https://typer.tiangolo.com/")
    utils.do_something_useful()


if __name__ == "__main__":
    app()
