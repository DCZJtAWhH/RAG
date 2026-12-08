from typing import Annotated

from fastapi import Path, Query
from pydantic import Field

BIGINT_MAX = 2**63 - 1
VERSION_NUMBER_MAX = 2**31 - 1

DatabaseID = Annotated[int, Field(strict=True, gt=0, le=BIGINT_MAX)]
DatabaseIDPath = Annotated[int, Path(gt=0, le=BIGINT_MAX)]
OptionalDatabaseIDQuery = Annotated[int | None, Query(gt=0, le=BIGINT_MAX)]
VersionNumberPath = Annotated[int, Path(gt=0, le=VERSION_NUMBER_MAX)]
