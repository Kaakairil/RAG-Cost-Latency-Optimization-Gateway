"""Request logging: persist one Request row per POST /ask call."""

from gateway.db.models import Request


def log_request(db, request_id=None, **fields):
    """Build and persist a Request row. `fields` map to model columns.

    The caller supplies already-computed values; this function only records.
    db is a SQLAlchemy Session.
    """
    row = Request(**fields)
    if request_id is not None:
        row.id = request_id
    db.add(row)
    db.commit()
    return row
