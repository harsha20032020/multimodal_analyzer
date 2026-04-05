"""Experiment definition shared across text, image, and video analyzers."""

from typing import Dict, Optional

from lmformatenforcer import JsonSchemaParser
from pydantic import BaseModel


class ExperimentSchema(BaseModel):
    experiment_name: str
    output_column: str
    prompt: str
    output_schema: Dict


class Experiment:
    """A single analysis task: a prompt, a JSON output schema, and a name.

    The output schema is enforced at generation time using lm-format-enforcer,
    so model outputs are guaranteed to be valid JSON matching the schema.
    """

    def __init__(
        self,
        prompt: str,
        experiment_name: str,
        output_schema: Dict,
        output_column: Optional[str] = None,
    ):
        self.config = ExperimentSchema(
            prompt=prompt,
            experiment_name=experiment_name,
            output_column=output_column or experiment_name,
            output_schema=output_schema,
        )
        self.parser = JsonSchemaParser(output_schema)

    def __repr__(self) -> str:
        return f"Experiment({self.config.experiment_name!r})"

    @property
    def name(self) -> str:
        return self.config.experiment_name

    @property
    def prompt(self) -> str:
        return self.config.prompt

    @property
    def output_column(self) -> str:
        return self.config.output_column

    @property
    def output_schema(self) -> Dict:
        return self.config.output_schema

    def get_schema_parser(self) -> JsonSchemaParser:
        return self.parser
