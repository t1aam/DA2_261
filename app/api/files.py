"""Phản hồi tải file: đúng media type và Content-Disposition (tên file ASCII do server đặt, không lấy từ đầu vào)."""
from fastapi import Response

MEDIA = {"xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "pdf": "application/pdf", "csv": "text/csv"}


def attachment(data, filename, kind):
    """Response nhị phân `data` kiểu `kind` (xlsx/pdf/csv) tải về với tên `filename`."""
    return Response(content=data, media_type=MEDIA[kind], headers={"Content-Disposition": f'attachment; filename="{filename}"'})
