from schemas import TicketRecord

record = TicketRecord(
    subscriber_id="TP00001",
    category="billing",
    urgency="3",
    wants_refund=True
)

print(record)
print(type(record.urgency))