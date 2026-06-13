"""
PashuMitra AI — Flask Backend + Frontend
Run: python app.py
"""
import os, sys, logging
from flask import Flask, request, jsonify
from flask_cors import CORS

os.environ.setdefault("DATABASE_URL",         "sqlite:///./pashumitra.db")
os.environ.setdefault("GROQ_API_KEY",         "")
os.environ.setdefault("SKIP_WHISPER_LOAD",    "1")
os.environ.setdefault("ENVIRONMENT",          "development")
os.environ.setdefault("DAILY_FREE_LIMIT",     "50")

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger("pashumitra")

sys.path.insert(0, os.path.dirname(__file__))

from app.services.ai_engine import ai_engine
from app.database            import engine as db_engine, Base, SessionLocal
from app.models              import Farmer, QueryLog, Animal, MilkLog, VaccinationRecord, VetBooking
from app.limits              import check_and_increment, get_usage

Base.metadata.create_all(bind=db_engine)
ai_engine.load()

# Groq optional
_groq = None
_groq_ok = False
_api_key = os.environ.get("GROQ_API_KEY", "").strip()
if _api_key:
    try:
        from groq import Groq
        _groq = Groq(api_key=_api_key)
        _groq_ok = True
    except Exception:
        pass

BASE_SYSTEM_PROMPT = """You are Pashumitra, expert livestock vet AI for Indian farmers.
Reply ONLY in simple Hindi (Devanagari). Be specific to the disease. Max 200 words.

Format EXACTLY:
🔍 संभावित बीमारी: [Hindi disease name]
📊 संभावना: [High/Medium/Low] | गंभीरता: [severity]

🏠 घर पर अभी करें:
1. [step]
2. [step]
3. [step]

💊 दवाई: [medicine]
💉 खुराक: [dosage brief]
🥗 आहार: [diet 1 line]
🛡️ बचाव: [prevention 1 line]

[if emergency]: 🚨 आज ही डॉक्टर बुलाएं — 07682-248683
[if contagious]: ⚠️ संक्रामक रोग — अन्य पशुओं से अलग करें!
📞 हेल्पलाइन: 1962"""

_sessions: dict = {}

def _groq_reply(phone: str, user_text: str, local: dict) -> str:
    conf_pct = int(local.get("confidence", 0) * 100)
    sev_map  = {"critical":"अति गंभीर 🔴","moderate":"सामान्य 🟡","mild":"हल्का 🟢"}
    context  = f"""किसान का संदेश: "{user_text}"
AI-detected: {local.get('hindi')} ({conf_pct}%) | {sev_map.get(local.get('severity',''),'')}
घरेलू उपचार: {local.get('home_remedy')}
दवाई: {local.get('medicine')} | खुराक: {local.get('dosage')}
आहार: {local.get('diet_advice')} | बचाव: {local.get('prevention')}
emergency={local.get('emergency')} contagious={local.get('is_contagious')}"""

    if phone not in _sessions:
        _sessions[phone] = []
    _sessions[phone].append({"role": "user", "content": context})
    r = _groq.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": BASE_SYSTEM_PROMPT}] + _sessions[phone][-4:],
        max_tokens=420, temperature=0.25,
    )
    reply = r.choices[0].message.content.strip()
    _sessions[phone].append({"role": "assistant", "content": reply})
    return reply

flask_app = Flask(__name__)
CORS(flask_app)

@flask_app.route("/api/diagnose", methods=["POST"])
def diagnose():
    body  = request.json or {}
    text  = (body.get("message") or "").strip()
    phone = body.get("phone", "demo").strip() or "demo"
    if not text:
        return jsonify({"error": "message required"}), 400

    allowed = check_and_increment(phone)
    if not allowed:
        usage = get_usage(phone)
        return jsonify({"limited": True,
            "message": "⚠️ आज की मुफ्त सलाह खत्म हो गई। कल फिर कोशिश करें।",
            "usage": usage}), 429

    local = ai_engine.check_symptoms(text)

    llm_reply = ""
    if _groq_ok:
        try:
            llm_reply = _groq_reply(phone, text, local)
        except Exception as e:
            logger.warning("Groq error: %s", e)

    try:
        db = SessionLocal()
        db.add(QueryLog(phone=phone, query_text=text[:500],
                        disease=local.get("disease"), severity=local.get("severity")))
        db.commit()
        db.close()
    except Exception as e:
        logger.warning("DB log error: %s", e)

    usage = get_usage(phone)
    return jsonify({
        "local":   local,
        "reply":   llm_reply,   # empty string if Groq unavailable
        "usage":   usage,
        "limited": False,
    })

@flask_app.route("/api/usage/<phone>")
def usage(phone):
    return jsonify(get_usage(phone))

@flask_app.route("/api/health")
def health():
    return jsonify({"status": "ok", "groq": _groq_ok, "ai_engine": ai_engine.loaded})


# ═══════════════════════════════════════════════════════════════════════════════
# 🐄  FEATURE 1 — FARMER DASHBOARD  (Milk Tracking)
# ═══════════════════════════════════════════════════════════════════════════════

@flask_app.route("/api/animals", methods=["GET"])
def get_animals():
    """List all animals for a farmer."""
    phone = request.args.get("phone", "").strip()
    if not phone:
        return jsonify({"error": "phone required"}), 400
    db = SessionLocal()
    try:
        animals = db.query(Animal).filter(Animal.phone == phone).all()
        return jsonify([{
            "id": a.id, "tag": a.tag,
            "animal_type": a.animal_type, "breed": a.breed or ""
        } for a in animals])
    finally:
        db.close()


@flask_app.route("/api/animals", methods=["POST"])
def add_animal():
    """Register a new animal for a farmer."""
    body = request.json or {}
    phone = body.get("phone", "").strip()
    tag   = body.get("tag", "").strip()
    if not phone or not tag:
        return jsonify({"error": "phone and tag required"}), 400
    db = SessionLocal()
    try:
        existing = db.query(Animal).filter(Animal.phone == phone, Animal.tag == tag).first()
        if existing:
            return jsonify({"error": "Animal tag already exists"}), 409
        animal = Animal(
            phone=phone,
            tag=tag,
            animal_type=body.get("animal_type", "cow"),
            breed=body.get("breed", ""),
        )
        db.add(animal)
        db.commit()
        db.refresh(animal)
        return jsonify({"id": animal.id, "tag": animal.tag, "message": "Animal added"}), 201
    finally:
        db.close()


@flask_app.route("/api/milk", methods=["POST"])
def log_milk():
    """Log milk yield for an animal on a given date."""
    body = request.json or {}
    phone      = body.get("phone", "").strip()
    animal_tag = body.get("animal_tag", "").strip()
    date_str   = body.get("date", "").strip()
    morning    = float(body.get("morning_l", 0) or 0)
    evening    = float(body.get("evening_l", 0) or 0)
    if not phone or not animal_tag or not date_str:
        return jsonify({"error": "phone, animal_tag, date required"}), 400
    db = SessionLocal()
    try:
        # Upsert: if entry for same date+animal exists, update it
        existing = db.query(MilkLog).filter(
            MilkLog.phone == phone,
            MilkLog.animal_tag == animal_tag,
            MilkLog.date == date_str
        ).first()
        if existing:
            existing.morning_l = morning
            existing.evening_l = evening
            existing.total_l   = morning + evening
            existing.notes     = body.get("notes", existing.notes)
        else:
            entry = MilkLog(
                phone=phone,
                animal_tag=animal_tag,
                date=date_str,
                morning_l=morning,
                evening_l=evening,
                total_l=morning + evening,
                notes=body.get("notes", ""),
            )
            db.add(entry)
        db.commit()
        return jsonify({"message": "Milk logged", "total_l": morning + evening})
    finally:
        db.close()


@flask_app.route("/api/milk/<phone>", methods=["GET"])
def get_milk(phone):
    """Get milk history for a farmer, optionally filtered by animal_tag."""
    animal_tag = request.args.get("animal_tag", "").strip()
    days       = int(request.args.get("days", 30))
    db = SessionLocal()
    try:
        q = db.query(MilkLog).filter(MilkLog.phone == phone)
        if animal_tag:
            q = q.filter(MilkLog.animal_tag == animal_tag)
        logs = q.order_by(MilkLog.date.desc()).limit(days * 10).all()
        return jsonify([{
            "date": m.date, "animal_tag": m.animal_tag,
            "morning_l": m.morning_l, "evening_l": m.evening_l,
            "total_l": m.total_l, "notes": m.notes or ""
        } for m in logs])
    finally:
        db.close()


@flask_app.route("/api/milk/summary/<phone>", methods=["GET"])
def milk_summary(phone):
    """Weekly/monthly totals per animal for dashboard stats."""
    db = SessionLocal()
    try:
        from datetime import date, timedelta
        today = date.today()
        week_start = str(today - timedelta(days=6))
        month_start = str(today.replace(day=1))

        all_logs = db.query(MilkLog).filter(MilkLog.phone == phone).all()
        summary = {}
        for m in all_logs:
            tag = m.animal_tag
            if tag not in summary:
                summary[tag] = {"week": 0.0, "month": 0.0, "total": 0.0, "entries": 0}
            summary[tag]["total"]   += m.total_l
            summary[tag]["entries"] += 1
            if m.date >= week_start:
                summary[tag]["week"] += m.total_l
            if m.date >= month_start:
                summary[tag]["month"] += m.total_l
        return jsonify(summary)
    finally:
        db.close()


# ═══════════════════════════════════════════════════════════════════════════════
# 💉  FEATURE 2 — VACCINATION REMINDERS
# ═══════════════════════════════════════════════════════════════════════════════

from app.services.ai_engine import VACCINATION_SCHEDULE as VAC_SCHEDULE

@flask_app.route("/api/vaccinations", methods=["GET"])
def get_vaccinations():
    """Get vaccination records for a farmer."""
    phone = request.args.get("phone", "").strip()
    if not phone:
        return jsonify({"error": "phone required"}), 400
    db = SessionLocal()
    try:
        records = db.query(VaccinationRecord).filter(
            VaccinationRecord.phone == phone
        ).order_by(VaccinationRecord.next_due).all()
        from datetime import date
        today = str(date.today())
        return jsonify([{
            "id": r.id, "animal_tag": r.animal_tag,
            "vaccine_name": r.vaccine_name, "last_given": r.last_given,
            "next_due": r.next_due, "reminder_sent": r.reminder_sent,
            "overdue": r.next_due < today, "notes": r.notes or ""
        } for r in records])
    finally:
        db.close()


@flask_app.route("/api/vaccinations", methods=["POST"])
def add_vaccination():
    """Record a vaccination given to an animal."""
    body = request.json or {}
    phone        = body.get("phone", "").strip()
    animal_tag   = body.get("animal_tag", "").strip()
    vaccine_name = body.get("vaccine_name", "").strip()
    last_given   = body.get("last_given", "").strip()
    if not phone or not animal_tag or not vaccine_name or not last_given:
        return jsonify({"error": "phone, animal_tag, vaccine_name, last_given required"}), 400

    # Calculate next_due from schedule
    from datetime import date, timedelta
    import calendar
    schedule = VAC_SCHEDULE.get(vaccine_name, {})
    interval_months = schedule.get("interval_months", 12)
    try:
        base = date.fromisoformat(last_given)
    except ValueError:
        return jsonify({"error": "last_given must be YYYY-MM-DD"}), 400

    # Add interval_months to the base date
    month = base.month - 1 + interval_months
    year  = base.year + month // 12
    month = month % 12 + 1
    day   = min(base.day, calendar.monthrange(year, month)[1])
    next_due_date = date(year, month, day)
    next_due = str(next_due_date)

    db = SessionLocal()
    try:
        rec = VaccinationRecord(
            phone=phone,
            animal_tag=animal_tag,
            vaccine_name=vaccine_name,
            last_given=last_given,
            next_due=next_due,
            notes=body.get("notes", ""),
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return jsonify({
            "id": rec.id, "next_due": next_due,
            "message": f"Vaccination recorded. अगला टीका: {next_due}"
        }), 201
    finally:
        db.close()


@flask_app.route("/api/vaccinations/due", methods=["GET"])
def due_vaccinations():
    """Get all vaccinations due in the next N days (default 30)."""
    days  = int(request.args.get("days", 30))
    phone = request.args.get("phone", "").strip()
    from datetime import date, timedelta
    today     = date.today()
    cutoff    = str(today + timedelta(days=days))
    today_str = str(today)
    db = SessionLocal()
    try:
        q = db.query(VaccinationRecord).filter(VaccinationRecord.next_due <= cutoff)
        if phone:
            q = q.filter(VaccinationRecord.phone == phone)
        records = q.order_by(VaccinationRecord.next_due).all()
        return jsonify([{
            "id": r.id, "phone": r.phone, "animal_tag": r.animal_tag,
            "vaccine_name": r.vaccine_name, "next_due": r.next_due,
            "overdue": r.next_due < today_str
        } for r in records])
    finally:
        db.close()


@flask_app.route("/api/vaccinations/send-reminders", methods=["POST"])
def send_vaccination_reminders():
    """
    Send WhatsApp reminders for vaccinations due in the next 7 days.
    Requires PHONE_ID and WA_TOKEN env vars.
    """
    from datetime import date, timedelta
    import requests as req
    today  = date.today()
    cutoff = str(today + timedelta(days=7))
    today_str = str(today)

    phone_id = os.environ.get("PHONE_ID", "").strip()
    wa_token = os.environ.get("WA_TOKEN", "").strip()
    if not phone_id or not wa_token:
        return jsonify({"error": "PHONE_ID and WA_TOKEN env vars required", "sent": 0}), 500

    db = SessionLocal()
    sent = 0
    errors = []
    try:
        due_records = db.query(VaccinationRecord).filter(
            VaccinationRecord.next_due <= cutoff,
            VaccinationRecord.reminder_sent == False
        ).all()

        for rec in due_records:
            overdue = rec.next_due < today_str
            if overdue:
                msg = (f"🚨 *पशुमित्र — टीका अतिदेय!*\n\n"
                       f"पशु: {rec.animal_tag}\n"
                       f"टीका: {rec.vaccine_name}\n"
                       f"देय तिथि: {rec.next_due} (अतिदेय ⚠️)\n\n"
                       f"कृपया आज ही नजदीकी पशु चिकित्सालय जाएं।\n📞 1962")
            else:
                days_left = (date.fromisoformat(rec.next_due) - today).days
                msg = (f"💉 *पशुमित्र — टीका अनुस्मारक*\n\n"
                       f"पशु: {rec.animal_tag}\n"
                       f"टीका: {rec.vaccine_name}\n"
                       f"देय तिथि: {rec.next_due} ({days_left} दिन में)\n\n"
                       f"नजदीकी PHC पर यह टीका मुफ्त में उपलब्ध है।\n📞 1962")
            try:
                resp = req.post(
                    f"https://graph.facebook.com/v18.0/{phone_id}/messages",
                    headers={"Authorization": f"Bearer {wa_token}"},
                    json={"messaging_product": "whatsapp", "to": rec.phone,
                          "type": "text", "text": {"body": msg}},
                    timeout=10
                )
                if resp.status_code in (200, 201):
                    rec.reminder_sent = True
                    sent += 1
                else:
                    errors.append(f"{rec.phone}: HTTP {resp.status_code}")
            except Exception as e:
                errors.append(f"{rec.phone}: {str(e)}")

        db.commit()
        return jsonify({"sent": sent, "errors": errors,
                        "message": f"{sent} रिमाइंडर भेजे गए"})
    finally:
        db.close()


# ═══════════════════════════════════════════════════════════════════════════════
# 👨‍⚕️  FEATURE 3 — VET TELECONSULT BOOKING (₹99)
# ═══════════════════════════════════════════════════════════════════════════════

# Available time slots for teleconsult
VET_SLOTS = ["09:00", "10:00", "11:00", "12:00", "14:00", "15:00", "16:00", "17:00"]


@flask_app.route("/api/vet/slots", methods=["GET"])
def get_vet_slots():
    """Get available slots for a given date."""
    date_str = request.args.get("date", "").strip()
    if not date_str:
        from datetime import date, timedelta
        date_str = str(date.today() + timedelta(days=1))
    db = SessionLocal()
    try:
        booked = db.query(VetBooking).filter(
            VetBooking.slot_date == date_str,
            VetBooking.booking_status == "confirmed"
        ).all()
        booked_times = {b.slot_time for b in booked}
        slots = [
            {"time": t, "available": t not in booked_times}
            for t in VET_SLOTS
        ]
        return jsonify({"date": date_str, "slots": slots, "fee": 99})
    finally:
        db.close()


@flask_app.route("/api/vet/book", methods=["POST"])
def book_vet():
    """Book a vet teleconsult slot for ₹99."""
    body = request.json or {}
    phone      = body.get("phone", "").strip()
    slot_date  = body.get("slot_date", "").strip()
    slot_time  = body.get("slot_time", "").strip()
    if not phone or not slot_date or not slot_time:
        return jsonify({"error": "phone, slot_date, slot_time required"}), 400
    if slot_time not in VET_SLOTS:
        return jsonify({"error": f"Invalid time. Choose from: {', '.join(VET_SLOTS)}"}), 400

    db = SessionLocal()
    try:
        # Check if slot is still available
        conflict = db.query(VetBooking).filter(
            VetBooking.slot_date == slot_date,
            VetBooking.slot_time == slot_time,
            VetBooking.booking_status == "confirmed"
        ).first()
        if conflict:
            return jsonify({"error": "यह स्लॉट पहले से बुक है। कोई और समय चुनें।"}), 409

        booking = VetBooking(
            phone=phone,
            farmer_name=body.get("farmer_name", ""),
            animal_tag=body.get("animal_tag", ""),
            complaint=body.get("complaint", ""),
            slot_date=slot_date,
            slot_time=slot_time,
            amount=99,
            payment_status="pending",
            booking_status="confirmed",
        )
        db.add(booking)
        db.commit()
        db.refresh(booking)

        # Send WhatsApp confirmation if configured
        _send_booking_whatsapp(phone, booking)

        return jsonify({
            "booking_id": booking.id,
            "slot_date": slot_date,
            "slot_time": slot_time,
            "amount": 99,
            "payment_status": "pending",
            "message": f"✅ बुकिंग पक्की! {slot_date} को {slot_time} बजे।\n₹99 का भुगतान कॉल से पहले करें।"
        }), 201
    finally:
        db.close()


@flask_app.route("/api/vet/bookings/<phone>", methods=["GET"])
def get_my_bookings(phone):
    """Get all bookings for a farmer."""
    db = SessionLocal()
    try:
        bookings = db.query(VetBooking).filter(
            VetBooking.phone == phone
        ).order_by(VetBooking.slot_date.desc(), VetBooking.slot_time.desc()).all()
        return jsonify([{
            "id": b.id, "slot_date": b.slot_date, "slot_time": b.slot_time,
            "animal_tag": b.animal_tag or "", "complaint": b.complaint or "",
            "amount": b.amount, "payment_status": b.payment_status,
            "booking_status": b.booking_status
        } for b in bookings])
    finally:
        db.close()


@flask_app.route("/api/vet/bookings/<int:booking_id>/cancel", methods=["POST"])
def cancel_booking(booking_id):
    """Cancel a booking."""
    body  = request.json or {}
    phone = body.get("phone", "").strip()
    db = SessionLocal()
    try:
        booking = db.query(VetBooking).filter(VetBooking.id == booking_id).first()
        if not booking:
            return jsonify({"error": "Booking not found"}), 404
        if booking.phone != phone:
            return jsonify({"error": "Unauthorized"}), 403
        if booking.booking_status == "cancelled":
            return jsonify({"error": "Already cancelled"}), 400
        booking.booking_status = "cancelled"
        db.commit()
        return jsonify({"message": "बुकिंग रद्द कर दी गई।", "id": booking_id})
    finally:
        db.close()


@flask_app.route("/api/vet/bookings/<int:booking_id>/pay", methods=["POST"])
def mark_paid(booking_id):
    """Mark booking payment as paid (after UPI/cash confirmation)."""
    body   = request.json or {}
    txn_id = body.get("txn_id", "").strip()
    db = SessionLocal()
    try:
        booking = db.query(VetBooking).filter(VetBooking.id == booking_id).first()
        if not booking:
            return jsonify({"error": "Booking not found"}), 404
        booking.payment_status = "paid"
        if txn_id:
            booking.txn_id = txn_id
        db.commit()
        return jsonify({"message": "भुगतान दर्ज किया गया।", "id": booking_id})
    finally:
        db.close()


def _send_booking_whatsapp(phone: str, booking: VetBooking):
    """Send WhatsApp confirmation for a vet booking."""
    phone_id = os.environ.get("PHONE_ID", "").strip()
    wa_token = os.environ.get("WA_TOKEN", "").strip()
    if not phone_id or not wa_token:
        return
    msg = (f"✅ *पशुमित्र — वेट परामर्श बुकिंग पक्की*\n\n"
           f"📅 तारीख: {booking.slot_date}\n"
           f"⏰ समय: {booking.slot_time} बजे\n"
           f"🐄 पशु: {booking.animal_tag or 'N/A'}\n"
           f"💰 शुल्क: ₹99\n\n"
           f"कृपया कॉल से 10 मिनट पहले UPI से ₹99 भेजें।\n"
           f"बुकिंग ID: #{booking.id}\n📞 1962")
    try:
        import requests as req
        req.post(
            f"https://graph.facebook.com/v18.0/{phone_id}/messages",
            headers={"Authorization": f"Bearer {wa_token}"},
            json={"messaging_product": "whatsapp", "to": phone,
                  "type": "text", "text": {"body": msg}},
            timeout=8
        )
    except Exception as e:
        logger.warning("Booking WA send error: %s", e)


@flask_app.route("/webhook", methods=["GET"])
def verify():
    if request.args.get("hub.verify_token") == "vetai2024":
        return request.args.get("hub.challenge", "")
    return "Forbidden", 403

@flask_app.route("/webhook", methods=["POST"])
def webhook():
    data = request.json or {}
    try:
        import requests as req
        value = data["entry"][0]["changes"][0]["value"]
        if "messages" in value:
            msg = value["messages"][0]
            if "text" in msg:
                local = ai_engine.check_symptoms(msg["text"]["body"])
                reply_text = _build_whatsapp(local)
                req.post(
                    f"https://graph.facebook.com/v18.0/{os.environ.get('PHONE_ID')}/messages",
                    headers={"Authorization": f"Bearer {os.environ.get('WA_TOKEN')}"},
                    json={"messaging_product":"whatsapp","to":msg["from"],
                          "type":"text","text":{"body": reply_text}},
                    timeout=10)
    except Exception as e:
        logger.error("Webhook error: %s", e)
    return "ok", 200

def _build_whatsapp(r: dict) -> str:
    sev = {"critical":"🔴 अति गंभीर","moderate":"🟡 सामान्य","mild":"🟢 हल्का"}.get(r["severity"],"⚪")
    lines = [
        f"🔍 बीमारी: {r['hindi']}",
        f"📊 {int(r['confidence']*100)}% | {sev}",
        f"🏠 घर पर करें: {r['home_remedy']}",
        f"💊 दवाई: {r['medicine']}",
        f"💉 खुराक: {r['dosage']}",
        f"🥗 आहार: {r['diet_advice']}",
    ]
    if r.get("emergency"):
        lines.append("🚨 तुरंत डॉक्टर बुलाएं — 07682-248683")
    lines.append("📞 हेल्पलाइन: 1962")
    return "\n".join(lines)

@flask_app.route("/")
def home():
    return FRONTEND_HTML

FRONTEND_HTML = """<!DOCTYPE html>
<html lang="hi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>पशुमित्र AI</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{--g:#1D9E75;--gd:#157a5a;--gl:#E8F8F2;--gm:#b7e8d3;--red:#dc2626;--amber:#d97706;--border:#e5e7eb;--text:#1a1a1a;--muted:#6b7280;--r:14px;--sh:0 4px 24px rgba(0,0,0,.10)}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f0faf5;color:var(--text);min-height:100vh;display:flex;flex-direction:column}

header{background:linear-gradient(135deg,#1D9E75,#0d7a57);color:#fff;padding:0 20px;display:flex;align-items:center;gap:14px;height:64px;box-shadow:0 2px 12px rgba(0,0,0,.18);position:sticky;top:0;z-index:100}
.brand h1{font-size:20px;font-weight:800}.brand p{font-size:12px;opacity:.8}
.live-pill{margin-left:auto;background:rgba(255,255,255,.15);border:1.5px solid rgba(255,255,255,.4);color:#fff;border-radius:20px;padding:4px 14px;font-size:11px;font-weight:700;display:flex;align-items:center;gap:6px}
.dot{width:8px;height:8px;border-radius:50%;background:#4ade80;box-shadow:0 0 6px #4ade80}

/* ── Tab Nav ── */
.tab-nav{background:#fff;border-bottom:2px solid var(--border);display:flex;overflow-x:auto;position:sticky;top:64px;z-index:99;box-shadow:0 2px 6px rgba(0,0,0,.05)}
.tab-nav::-webkit-scrollbar{height:0}
.tab-btn{flex:1;min-width:90px;padding:13px 10px 11px;border:none;background:none;cursor:pointer;font-size:12px;font-weight:600;color:var(--muted);border-bottom:3px solid transparent;transition:all .18s;font-family:inherit;white-space:nowrap}
.tab-btn.active{color:var(--g);border-bottom-color:var(--g)}
.tab-btn:hover:not(.active){color:var(--text)}

.page{max-width:800px;margin:0 auto;width:100%;padding:18px 14px 40px;flex:1;display:flex;flex-direction:column;gap:14px}
.tab-pane{display:none}.tab-pane.active{display:flex;flex-direction:column;gap:14px}

.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.stat{background:#fff;border-radius:var(--r);padding:14px;text-align:center;box-shadow:0 1px 6px rgba(0,0,0,.06)}
.stat .n{font-size:22px;font-weight:800;color:var(--g)}.stat .l{font-size:11px;color:var(--muted);margin-top:2px}

.sec-lbl{font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-bottom:7px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{background:#fff;border:1.5px solid var(--g);color:var(--g);border-radius:20px;padding:7px 13px;font-size:13px;cursor:pointer;transition:all .18s;font-family:inherit}
.chip:hover{background:var(--g);color:#fff;transform:translateY(-1px);box-shadow:0 3px 10px rgba(29,158,117,.3)}

.chat-card{background:#fff;border-radius:var(--r);box-shadow:var(--sh);overflow:hidden;display:flex;flex-direction:column;min-height:420px}
.chat-top{background:var(--gl);border-bottom:1px solid var(--gm);padding:10px 16px;display:flex;justify-content:space-between;align-items:center}
.chat-top span{font-size:13px;font-weight:600;color:var(--gd)}
.ubadge{font-size:11px;background:var(--g);color:#fff;border-radius:20px;padding:3px 10px}
.msgs{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:14px;scroll-behavior:smooth;min-height:300px}
.msg-user{align-self:flex-end;display:flex;flex-direction:column;align-items:flex-end;gap:3px;max-width:80%}
.msg-user .bbl{background:var(--g);color:#fff;padding:11px 15px;border-radius:16px 16px 4px 16px;font-size:14px;line-height:1.6;word-break:break-word}
.msg-user .ts{font-size:10px;color:var(--muted)}
.msg-bot{align-self:flex-start;max-width:92%;width:100%}
.disease-card{background:#fff;border:1.5px solid var(--border);border-radius:var(--r);overflow:hidden;box-shadow:0 2px 10px rgba(0,0,0,.07)}
.card-head{padding:12px 16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px}
.card-head.critical{background:#fff1f1;border-bottom:2px solid #fca5a5}
.card-head.moderate{background:#fffbeb;border-bottom:2px solid #fcd34d}
.card-head.mild{background:#f0fdf4;border-bottom:2px solid #86efac}
.card-head.unknown{background:#f9fafb;border-bottom:1px solid var(--border)}
.disease-name{font-size:17px;font-weight:800}
.card-head.critical .disease-name{color:#b91c1c}
.card-head.moderate .disease-name{color:#92400e}
.card-head.mild .disease-name{color:#065f46}
.card-head.unknown .disease-name{color:var(--muted)}
.conf-badge{font-size:12px;font-weight:700;padding:3px 10px;border-radius:12px}
.card-head.critical .conf-badge{background:#fee2e2;color:#b91c1c}
.card-head.moderate .conf-badge{background:#fef3c7;color:#92400e}
.card-head.mild .conf-badge{background:#d1fae5;color:#065f46}
.card-head.unknown .conf-badge{background:#f3f4f6;color:var(--muted)}
.card-body{padding:14px 16px;display:flex;flex-direction:column;gap:10px;font-size:13.5px;line-height:1.7}
.row{display:flex;gap:10px}
.row .icon{font-size:16px;flex-shrink:0;margin-top:1px}
.row .label{font-weight:700;color:#374151;margin-bottom:2px}
.row .val{color:#374151}
.steps{list-style:none;padding:0;margin:0;display:flex;flex-direction:column;gap:4px}
.steps li{display:flex;gap:7px;align-items:flex-start}
.steps li .num{background:var(--g);color:#fff;border-radius:50%;width:18px;height:18px;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:2px}
.alert-row{display:flex;gap:8px;align-items:flex-start;padding:8px 12px;border-radius:8px;font-size:13px;font-weight:600}
.alert-emergency{background:#fee2e2;color:#b91c1c}
.alert-contagious{background:#fef3c7;color:#92400e}
.diff-section{padding:0 16px 12px;font-size:12px;color:var(--muted)}
.diff-section strong{color:#374151}
.card-foot{padding:10px 16px;background:#f9fafb;border-top:1px solid var(--border);font-size:12px;color:var(--muted);display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.card-foot a{color:var(--g);font-weight:700;text-decoration:none}
.msg-bot .ts{font-size:10px;color:var(--muted);margin-top:4px;padding-left:4px}
.typing-bbl{background:#f5f7f9;border:1px solid var(--border);border-radius:16px 16px 16px 4px;padding:14px 18px;display:inline-flex;gap:5px;align-items:center}
.dot-anim{width:7px;height:7px;border-radius:50%;background:var(--g);animation:blink 1.2s infinite}
.dot-anim:nth-child(2){animation-delay:.2s}.dot-anim:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.2}40%{opacity:1}}
.welcome-bbl{background:#f5f7f9;border:1px solid var(--border);border-radius:16px 16px 16px 4px;padding:14px 16px;font-size:14px;line-height:1.8}
.inp-wrap{display:flex;gap:10px;padding:13px 14px;border-top:1px solid var(--border);background:#fafafa}
.inp-wrap input{flex:1;padding:11px 15px;border:1.5px solid var(--border);border-radius:10px;font-size:14px;font-family:inherit;outline:none;background:#fff;transition:border .15s}
.inp-wrap input:focus{border-color:var(--g);box-shadow:0 0 0 3px rgba(29,158,117,.12)}
.inp-wrap input::placeholder{color:#9ca3af}
.send-btn{background:var(--g);color:#fff;border:none;border-radius:10px;padding:11px 22px;font-size:14px;cursor:pointer;font-weight:700;transition:all .18s}
.send-btn:hover:not(:disabled){background:var(--gd)}
.send-btn:disabled{opacity:.45;cursor:not-allowed}
.contact-bar{background:#fff;border-radius:var(--r);padding:13px 16px;box-shadow:0 1px 6px rgba(0,0,0,.06);display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:13px}
.contact-bar a{color:var(--g);font-weight:700;text-decoration:none}
.contact-bar a:hover{text-decoration:underline}
.sep{width:1px;height:20px;background:var(--border)}

/* ── Shared card/form styles ── */
.card{background:#fff;border-radius:var(--r);box-shadow:var(--sh);padding:18px}
.card h3{font-size:15px;font-weight:700;margin-bottom:14px;color:var(--gd)}
.form-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.form-grid.one{grid-template-columns:1fr}
@media(max-width:520px){.form-grid{grid-template-columns:1fr}}
.fld{display:flex;flex-direction:column;gap:5px}
.fld label{font-size:12px;font-weight:600;color:var(--muted)}
.fld input,.fld select,.fld textarea{padding:9px 12px;border:1.5px solid var(--border);border-radius:8px;font-size:13px;font-family:inherit;outline:none;background:#fff;transition:border .15s;width:100%}
.fld input:focus,.fld select:focus,.fld textarea:focus{border-color:var(--g);box-shadow:0 0 0 3px rgba(29,158,117,.10)}
.fld textarea{resize:vertical;min-height:70px}
.btn{background:var(--g);color:#fff;border:none;border-radius:9px;padding:10px 20px;font-size:13px;font-weight:700;cursor:pointer;font-family:inherit;transition:all .18s}
.btn:hover{background:var(--gd)}.btn:disabled{opacity:.45;cursor:not-allowed}
.btn-outline{background:#fff;color:var(--g);border:1.5px solid var(--g)}
.btn-outline:hover{background:var(--gl)}
.btn-red{background:#dc2626}.btn-red:hover{background:#b91c1c}

/* ── Milk Dashboard ── */
.animal-pills{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}
.apill{padding:6px 14px;border-radius:20px;border:1.5px solid var(--border);font-size:12px;font-weight:600;cursor:pointer;background:#fff;transition:all .18s}
.apill.sel{background:var(--g);color:#fff;border-color:var(--g)}
.milk-table{width:100%;border-collapse:collapse;font-size:13px}
.milk-table th{background:var(--gl);padding:8px 10px;text-align:left;font-weight:700;font-size:12px;color:var(--gd)}
.milk-table td{padding:8px 10px;border-bottom:1px solid #f0f0f0}
.milk-table tr:hover td{background:#f9fffe}
.milk-total-row{font-weight:700;background:#f0fdf4}
.chart-wrap{background:#fff;border-radius:var(--r);padding:14px;box-shadow:0 1px 6px rgba(0,0,0,.06)}
.chart-bar-row{display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:12px}
.chart-bar-label{width:70px;text-align:right;color:var(--muted);flex-shrink:0}
.chart-bar-track{flex:1;background:#e5e7eb;border-radius:4px;height:20px;position:relative;overflow:hidden}
.chart-bar-fill{height:100%;background:linear-gradient(90deg,var(--g),#34d399);border-radius:4px;transition:width .5s}
.chart-bar-val{position:absolute;right:6px;top:50%;transform:translateY(-50%);font-size:11px;font-weight:700;color:#065f46}
.summary-row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}
.sum-box{background:var(--gl);border-radius:10px;padding:10px;text-align:center}
.sum-box .sv{font-size:20px;font-weight:800;color:var(--gd)}
.sum-box .sl{font-size:11px;color:var(--muted);margin-top:2px}

/* ── Vaccination ── */
.vac-list{display:flex;flex-direction:column;gap:8px}
.vac-item{background:#fff;border-radius:10px;border:1.5px solid var(--border);padding:12px 14px;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.vac-item.overdue{border-color:#fca5a5;background:#fff8f8}
.vac-item.soon{border-color:#fcd34d;background:#fffdf0}
.vac-item.ok{border-color:#86efac;background:#f0fdf4}
.vac-badge{border-radius:20px;padding:3px 10px;font-size:11px;font-weight:700;flex-shrink:0}
.vac-badge.overdue{background:#fee2e2;color:#b91c1c}
.vac-badge.soon{background:#fef3c7;color:#92400e}
.vac-badge.ok{background:#d1fae5;color:#065f46}
.vac-info{flex:1}
.vac-info .vi-name{font-weight:700;font-size:14px}
.vac-info .vi-sub{font-size:12px;color:var(--muted);margin-top:2px}
.empty-state{text-align:center;padding:30px;color:var(--muted);font-size:13px}

/* ── Vet Booking ── */
.slot-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px}
@media(max-width:440px){.slot-grid{grid-template-columns:repeat(3,1fr)}}
.slot-btn{padding:10px 4px;border-radius:8px;border:1.5px solid var(--border);background:#fff;font-size:13px;font-weight:600;cursor:pointer;text-align:center;transition:all .18s;font-family:inherit}
.slot-btn.available:hover{border-color:var(--g);background:var(--gl)}
.slot-btn.selected{background:var(--g);color:#fff;border-color:var(--g)}
.slot-btn.booked{background:#f3f4f6;color:#9ca3af;cursor:not-allowed;text-decoration:line-through}
.booking-card{border-radius:10px;border:1.5px solid #86efac;background:#f0fdf4;padding:14px;font-size:13px;line-height:1.8}
.booking-card.pending{border-color:#fcd34d;background:#fffdf0}
.booking-card.cancelled{border-color:#fca5a5;background:#fff8f8;opacity:.7}
.fee-badge{display:inline-block;background:#1D9E75;color:#fff;border-radius:20px;padding:4px 14px;font-size:13px;font-weight:700;margin-bottom:10px}

footer{text-align:center;font-size:11px;color:var(--muted);padding:10px 0 6px}
.msgs::-webkit-scrollbar{width:5px}.msgs::-webkit-scrollbar-thumb{background:#d1d5db;border-radius:4px}
.toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%);background:#1a1a1a;color:#fff;padding:10px 20px;border-radius:10px;font-size:13px;z-index:9999;opacity:0;transition:opacity .3s;pointer-events:none}
.toast.show{opacity:1}
</style>
</head>
<body>
<header>
  <div style="font-size:28px">🐄</div>
  <div class="brand"><h1>पशुमित्र AI</h1><p>पशु चिकित्सा सहायक — Chhatarpur Pilot</p></div>
  <div class="live-pill"><div class="dot" id="sdot"></div>LIVE</div>
</header>

<!-- Tab Navigation -->
<div class="tab-nav">
  <button class="tab-btn active" onclick="showTab('chat')" id="tb-chat">💬 AI सलाह</button>
  <button class="tab-btn" onclick="showTab('milk')" id="tb-milk">🥛 दूध ट्रैकर</button>
  <button class="tab-btn" onclick="showTab('vacc')" id="tb-vacc">💉 टीकाकरण</button>
  <button class="tab-btn" onclick="showTab('vet')" id="tb-vet">👨‍⚕️ वेट बुकिंग</button>
</div>

<div class="page">

<!-- ══════════════════════════════════════════════════════
     TAB 1 — AI CHAT
══════════════════════════════════════════════════════ -->
<div class="tab-pane active" id="pane-chat">
  <div class="stats">
    <div class="stat"><div class="n">9+</div><div class="l">रोग पहचाने</div></div>
    <div class="stat"><div class="n" id="qc">0</div><div class="l">आज के सवाल</div></div>
    <div class="stat"><div class="n">मुफ्त</div><div class="l">बिल्कुल नि:शुल्क</div></div>
  </div>
  <div>
    <div class="sec-lbl">जल्दी पूछें — एक क्लिक में</div>
    <div class="chips">
      <button class="chip" onclick="ask('gaay ke munh mein chhaale hain aur khur mein ghav hai langda rahi hai')">🐄 खुरपका</button>
      <button class="chip" onclick="ask('than mein sujan hai doodh bilkul kam ho gaya than sakht hai')">🍼 थनैला</button>
      <button class="chip" onclick="ask('bakri ko bukhaar hai naak beh rahi hai dast lag rahe hain')">🐐 PPR</button>
      <button class="chip" onclick="ask('bachde ko khaansi hai saans lene mein takleef naak se paani')">🫁 BRD</button>
      <button class="chip" onclick="ask('murgi ki gardan ghoom gayi hai hara pakhana aa raha')">🐔 रानीखेत</button>
      <button class="chip" onclick="ask('gaay ka pet baayi taraf fool gaya afara gas hai')">🫃 अफारा</button>
    </div>
  </div>
  <div class="chat-card">
    <div class="chat-top">
      <span>💬 पशुमित्र से बात करें</span>
      <span class="ubadge" id="ulbl">आज: 0 सवाल</span>
    </div>
    <div class="msgs" id="msgs">
      <div class="msg-bot">
        <div class="welcome-bbl">नमस्ते! 🙏 मैं <strong>पशुमित्र AI</strong> हूँ।<br><br>
          अपने पशु के लक्षण लिखें — जैसे <em>"गाय के मुंह में छाले हैं"</em><br>
          ✅ कौन सी बीमारी है &nbsp;✅ घर पर क्या करें<br>
          ✅ कौन सी दवाई लें &nbsp;✅ कब डॉक्टर बुलाएं</div>
      </div>
    </div>
    <div class="inp-wrap">
      <input id="inp" type="text" placeholder="लक्षण लिखें... जैसे: गाय खाना नहीं खा रही" autocomplete="off" onkeydown="if(event.key==='Enter')send()"/>
      <button class="send-btn" id="sbtn" onclick="send()">भेजें ➤</button>
    </div>
  </div>
  <div class="contact-bar">
    <span>📞 जिला पशु चिकित्सा:</span>
    <a href="tel:07682248683">07682-248683</a>
    <div class="sep"></div>
    <span>हेल्पलाइन:</span>
    <a href="tel:1962">1962</a>
    <div class="sep"></div>
    <span style="font-size:12px;color:var(--muted)">24×7</span>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════
     TAB 2 — MILK TRACKER
══════════════════════════════════════════════════════ -->
<div class="tab-pane" id="pane-milk">
  <!-- Add animal -->
  <div class="card">
    <h3>🐄 नया पशु जोड़ें</h3>
    <div class="form-grid">
      <div class="fld"><label>पशु का नाम / टैग *</label><input id="m-tag" placeholder="जैसे: लक्ष्मी, Tag-03"/></div>
      <div class="fld"><label>प्रकार</label>
        <select id="m-type"><option value="cow">गाय</option><option value="buffalo">भैंस</option><option value="goat">बकरी</option></select>
      </div>
      <div class="fld"><label>नस्ल (वैकल्पिक)</label><input id="m-breed" placeholder="जैसे: HF, Murrah"/></div>
      <div class="fld" style="justify-content:flex-end;align-items:flex-end">
        <button class="btn" onclick="addAnimal()">+ जोड़ें</button>
      </div>
    </div>
  </div>

  <!-- Log milk -->
  <div class="card">
    <h3>🥛 दूध दर्ज करें</h3>
    <div class="animal-pills" id="animal-pills"><span style="font-size:12px;color:var(--muted)">पहले पशु जोड़ें...</span></div>
    <div class="form-grid">
      <div class="fld"><label>तारीख *</label><input type="date" id="m-date"/></div>
      <div class="fld"><label>सुबह (लीटर)</label><input type="number" id="m-morning" step="0.1" min="0" placeholder="0.0"/></div>
      <div class="fld"><label>शाम (लीटर)</label><input type="number" id="m-evening" step="0.1" min="0" placeholder="0.0"/></div>
      <div class="fld" style="justify-content:flex-end;align-items:flex-end">
        <button class="btn" onclick="logMilk()">💾 सेव करें</button>
      </div>
    </div>
  </div>

  <!-- Summary + Chart -->
  <div class="card" id="milk-summary-card" style="display:none">
    <h3>📊 सारांश</h3>
    <div class="summary-row" id="milk-summary"></div>
    <div class="sec-lbl">पिछले 14 दिन</div>
    <div class="chart-wrap" id="milk-chart"></div>
  </div>

  <!-- History table -->
  <div class="card" id="milk-history-card" style="display:none">
    <h3>📋 दूध इतिहास</h3>
    <div style="overflow-x:auto"><table class="milk-table" id="milk-table">
      <thead><tr><th>तारीख</th><th>पशु</th><th>सुबह</th><th>शाम</th><th>कुल</th></tr></thead>
      <tbody id="milk-tbody"></tbody>
    </table></div>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════
     TAB 3 — VACCINATION REMINDERS
══════════════════════════════════════════════════════ -->
<div class="tab-pane" id="pane-vacc">
  <!-- Add record -->
  <div class="card">
    <h3>💉 टीकाकरण दर्ज करें</h3>
    <div class="form-grid">
      <div class="fld"><label>पशु का टैग *</label><input id="v-tag" placeholder="जैसे: लक्ष्मी"/></div>
      <div class="fld"><label>टीका *</label>
        <select id="v-vac">
          <option value="FMD">FMD — खुरपका-मुँहपका</option>
          <option value="HS">HS — गलघोंटू</option>
          <option value="BQ">BQ — लंगड़िया बुखार</option>
          <option value="PPR">PPR — बकरी का प्लेग</option>
          <option value="Newcastle">Newcastle — रानीखेत</option>
          <option value="Brucellosis">Brucellosis — ब्रुसेलोसिस</option>
          <option value="Theileria">Theileria — थिलेरिया</option>
        </select>
      </div>
      <div class="fld"><label>दिया गया दिनांक *</label><input type="date" id="v-date"/></div>
      <div class="fld" style="justify-content:flex-end;align-items:flex-end">
        <button class="btn" onclick="addVaccination()">+ दर्ज करें</button>
      </div>
    </div>
  </div>

  <!-- Due list -->
  <div class="card">
    <h3>📅 टीकाकरण कार्यक्रम</h3>
    <div id="vac-list" class="vac-list"><div class="empty-state">कोई रिकॉर्ड नहीं। ऊपर से टीका दर्ज करें।</div></div>
  </div>

  <!-- Reminder info -->
  <div class="card" style="background:var(--gl);border:1.5px solid var(--gm)">
    <div style="font-size:13px;line-height:1.8;color:var(--gd)">
      📱 <strong>WhatsApp रिमाइंडर:</strong> जब टीके की तिथि 7 दिन में हो, पशुमित्र स्वयं WhatsApp पर याद दिलाएगा।<br>
      📞 सरकारी PHC पर FMD, HS, BQ, PPR, Ranikhet टीके <strong>मुफ्त</strong> मिलते हैं।
    </div>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════
     TAB 4 — VET TELECONSULT BOOKING
══════════════════════════════════════════════════════ -->
<div class="tab-pane" id="pane-vet">
  <div class="card" style="background:linear-gradient(135deg,#1D9E75,#0d7a57);color:#fff">
    <div style="display:flex;align-items:center;gap:14px">
      <div style="font-size:40px">👨‍⚕️</div>
      <div>
        <div style="font-size:17px;font-weight:800">वेट टेलीकंसल्ट</div>
        <div style="font-size:13px;opacity:.9;margin-top:3px">प्रशिक्षित पशु चिकित्सक से सीधे फोन/वीडियो पर सलाह</div>
        <div class="fee-badge" style="margin-top:8px">₹99 प्रति परामर्श</div>
      </div>
    </div>
  </div>

  <!-- Book form -->
  <div class="card" id="book-card">
    <h3>📅 अपॉइंटमेंट बुक करें</h3>
    <div class="form-grid">
      <div class="fld"><label>आपका नाम</label><input id="b-name" placeholder="किसान का नाम"/></div>
      <div class="fld"><label>पशु का टैग</label><input id="b-animal" placeholder="जैसे: लक्ष्मी"/></div>
      <div class="fld one"><label>समस्या / लक्षण</label><textarea id="b-complaint" placeholder="पशु की समस्या लिखें..."></textarea></div>
      <div class="fld"><label>तारीख *</label><input type="date" id="b-date" oninput="loadSlots()"/></div>
    </div>
    <div style="margin-top:12px">
      <div class="sec-lbl">समय चुनें</div>
      <div class="slot-grid" id="slot-grid"><div style="font-size:12px;color:var(--muted);grid-column:1/-1">तारीख चुनें...</div></div>
    </div>
    <div style="margin-top:14px;display:flex;gap:10px;flex-wrap:wrap;align-items:center">
      <button class="btn" onclick="bookVet()">✅ बुक करें — ₹99</button>
      <span style="font-size:12px;color:var(--muted)">भुगतान कॉल से पहले UPI द्वारा</span>
    </div>
  </div>

  <!-- My bookings -->
  <div class="card">
    <h3>📋 मेरी बुकिंग</h3>
    <div id="my-bookings"><div class="empty-state">अभी कोई बुकिंग नहीं।</div></div>
  </div>
</div>

</div><!-- .page -->

<footer>पशुमित्र AI — Chhatarpur, Madhya Pradesh | Pilot v1.0 | AI सलाह है — गंभीर स्थिति में डॉक्टर से मिलें</footer>
<div class="toast" id="toast"></div>

<script>
// ── Shared state ──────────────────────────────────────────────────────────────
const PHONE = localStorage.getItem('pm_phone') || ("web_" + Math.random().toString(36).slice(2,8));
localStorage.setItem('pm_phone', PHONE);

let _animals = [];
let _selAnimal = null;
let _selSlot = null;

function ts(){const d=new Date();return d.getHours().toString().padStart(2,'0')+':'+d.getMinutes().toString().padStart(2,'0')}

function toast(msg, duration=2800){
  const t=document.getElementById('toast');
  t.textContent=msg;t.classList.add('show');
  setTimeout(()=>t.classList.remove('show'),duration);
}

// ── Tab switching ─────────────────────────────────────────────────────────────
function showTab(name){
  document.querySelectorAll('.tab-pane').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.getElementById('pane-'+name).classList.add('active');
  document.getElementById('tb-'+name).classList.add('active');
  if(name==='milk') loadAnimals();
  if(name==='vacc') loadVaccinations();
  if(name==='vet'){loadMyBookings();setDefaultDate();}
}

// ═══════════════════════════════════════════════════════
// TAB 1 — AI CHAT
// ═══════════════════════════════════════════════════════
function addUser(text){
  const msgs=document.getElementById('msgs');
  const d=document.createElement('div');d.className='msg-user';
  d.innerHTML=`<div class="bbl">${text.replace(/</g,'&lt;')}</div><div class="ts">${ts()}</div>`;
  msgs.appendChild(d);scrollChat();
}
function showTyping(){
  const d=document.createElement('div');d.id='typing';d.className='msg-bot';
  d.innerHTML='<div class="typing-bbl"><div class="dot-anim"></div><div class="dot-anim"></div><div class="dot-anim"></div></div>';
  document.getElementById('msgs').appendChild(d);scrollChat();
}
function removeTyping(){const e=document.getElementById('typing');if(e)e.remove();}
function scrollChat(){const m=document.getElementById('msgs');m.scrollTop=m.scrollHeight;}

function buildCard(local,llm_reply){
  const sev=local.severity||'unknown';
  const sevLabel={critical:'🔴 अति गंभीर',moderate:'🟡 सामान्य',mild:'🟢 हल्का',unknown:'⚪ अज्ञात'}[sev]||'';
  const conf=Math.round((local.confidence||0)*100);
  const remedySteps=(local.home_remedy||'').split(/[.।;]/).map(s=>s.trim()).filter(Boolean);
  const stepsHtml=remedySteps.map((s,i)=>`<li><div class="num">${i+1}</div><span>${s}</span></li>`).join('');
  const emergencyHtml=local.emergency?`<div class="alert-row alert-emergency">🚨 गंभीर! डॉक्टर बुलाएं — <a href="tel:07682248683" style="color:inherit">07682-248683</a></div>`:'';
  const contagiousHtml=local.is_contagious?`<div class="alert-row alert-contagious">⚠️ संक्रामक — अन्य पशुओं से अलग करें!</div>`:'';
  const diffHtml=(local.differential||[]).length?`<div class="diff-section"><strong>अन्य संभावना:</strong> ${local.differential.map(d=>`${d.hindi} (${d.probability})`).join(' | ')}</div>`:'';
  const llmHtml=llm_reply?`<div style="padding:10px 16px 0;font-size:13px;color:#374151;border-top:1px solid var(--border);white-space:pre-wrap">${llm_reply.replace(/</g,'&lt;')}</div>`:'';
  return `<div class="disease-card"><div class="card-head ${sev}">
    <div class="disease-name">${local.hindi||'लक्षण अस्पष्ट'}</div>
    <div class="conf-badge">${sevLabel}&nbsp;|&nbsp;${conf}%</div></div>
  <div class="card-body">
    <div class="row"><div class="icon">🏠</div><div class="content"><div class="label">घर पर:</div><ul class="steps">${stepsHtml}</ul></div></div>
    <div class="row"><div class="icon">💊</div><div class="content"><div class="label">दवाई:</div><div class="val">${local.medicine||'—'}</div></div></div>
    <div class="row"><div class="icon">💉</div><div class="content"><div class="label">खुराक:</div><div class="val">${local.dosage||'—'}</div></div></div>
    <div class="row"><div class="icon">🥗</div><div class="content"><div class="label">आहार:</div><div class="val">${local.diet_advice||'—'}</div></div></div>
    <div class="row"><div class="icon">🛡️</div><div class="content"><div class="label">बचाव:</div><div class="val">${local.prevention||'—'}</div></div></div>
    ${emergencyHtml}${contagiousHtml}</div>
  ${diffHtml}${llmHtml}
  <div class="card-foot"><span>📍 ${local.nearest_shop||'नजदीकी पशु चिकित्सालय'}</span><span style="margin-left:auto">📞 <a href="tel:1962">1962</a></span></div></div>`;
}
function addBot(local,llm_reply){
  const d=document.createElement('div');d.className='msg-bot';
  d.innerHTML=buildCard(local,llm_reply)+`<div class="ts">${ts()}</div>`;
  document.getElementById('msgs').appendChild(d);scrollChat();
}
function addError(msg){
  const d=document.createElement('div');d.className='msg-bot';
  d.innerHTML=`<div class="welcome-bbl" style="color:var(--red)">❌ ${msg}</div>`;
  document.getElementById('msgs').appendChild(d);scrollChat();
}
function updateUsage(u){
  document.getElementById('ulbl').textContent=`आज: ${u.used}/${u.limit} सवाल`;
  document.getElementById('qc').textContent=u.used;
}
function ask(text){document.getElementById('inp').value=text;send();}
async function send(){
  const inp=document.getElementById('inp'),btn=document.getElementById('sbtn');
  const text=inp.value.trim();if(!text)return;
  addUser(text);inp.value='';btn.disabled=true;showTyping();
  try{
    const res=await fetch('/api/diagnose',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:text,phone:PHONE})});
    const data=await res.json();removeTyping();
    if(data.limited){addError(data.message||'सीमा समाप्त');}
    else{addBot(data.local,data.reply);if(data.usage)updateUsage(data.usage);}
  }catch(e){removeTyping();addError('कनेक्शन में समस्या।');}
  btn.disabled=false;inp.focus();
}

// ═══════════════════════════════════════════════════════
// TAB 2 — MILK TRACKER
// ═══════════════════════════════════════════════════════
async function loadAnimals(){
  try{
    const r=await fetch(`/api/animals?phone=${encodeURIComponent(PHONE)}`);
    _animals=await r.json();
    renderAnimalPills();
    if(_animals.length>0&&!_selAnimal)_selAnimal=_animals[0].tag;
    loadMilkData();
  }catch(e){console.error(e);}
}

function renderAnimalPills(){
  const wrap=document.getElementById('animal-pills');
  if(_animals.length===0){wrap.innerHTML='<span style="font-size:12px;color:var(--muted)">पहले पशु जोड़ें...</span>';return;}
  wrap.innerHTML=_animals.map(a=>
    `<button class="apill${_selAnimal===a.tag?' sel':''}" onclick="selectAnimal('${a.tag}')">${a.tag}</button>`
  ).join('');
}

function selectAnimal(tag){_selAnimal=tag;renderAnimalPills();loadMilkData();}

async function addAnimal(){
  const tag=document.getElementById('m-tag').value.trim();
  const type=document.getElementById('m-type').value;
  const breed=document.getElementById('m-breed').value.trim();
  if(!tag){toast('पशु का नाम/टैग जरूरी है');return;}
  try{
    const r=await fetch('/api/animals',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({phone:PHONE,tag,animal_type:type,breed})});
    const d=await r.json();
    if(r.ok){
      toast('✅ '+d.message);
      document.getElementById('m-tag').value='';
      document.getElementById('m-breed').value='';
      _selAnimal=tag;
      loadAnimals();
    }else{toast('❌ '+d.error);}
  }catch(e){toast('❌ कनेक्शन में समस्या');}
}

async function logMilk(){
  if(!_selAnimal){toast('पहले पशु चुनें');return;}
  const date=document.getElementById('m-date').value;
  const morning=parseFloat(document.getElementById('m-morning').value)||0;
  const evening=parseFloat(document.getElementById('m-evening').value)||0;
  if(!date){toast('तारीख जरूरी है');return;}
  if(morning===0&&evening===0){toast('कम से कम एक मात्रा दर्ज करें');return;}
  try{
    const r=await fetch('/api/milk',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({phone:PHONE,animal_tag:_selAnimal,date,morning_l:morning,evening_l:evening})});
    const d=await r.json();
    if(r.ok){
      toast(`✅ दूध दर्ज: ${d.total_l.toFixed(1)}L`);
      document.getElementById('m-morning').value='';
      document.getElementById('m-evening').value='';
      loadMilkData();
    }else{toast('❌ '+d.error);}
  }catch(e){toast('❌ कनेक्शन में समस्या');}
}

async function loadMilkData(){
  if(_animals.length===0){
    document.getElementById('milk-summary-card').style.display='none';
    document.getElementById('milk-history-card').style.display='none';
    return;
  }
  try{
    const qs=_selAnimal?`&animal_tag=${encodeURIComponent(_selAnimal)}`:'';
    const [histRes,sumRes]=await Promise.all([
      fetch(`/api/milk/${encodeURIComponent(PHONE)}?days=30${qs}`),
      fetch(`/api/milk/summary/${encodeURIComponent(PHONE)}`)
    ]);
    const hist=await histRes.json();
    const sumData=await sumRes.json();
    renderMilkChart(hist);
    renderMilkSummary(sumData);
    renderMilkTable(hist);
    document.getElementById('milk-summary-card').style.display=hist.length>0?'block':'none';
    document.getElementById('milk-history-card').style.display=hist.length>0?'block':'none';
  }catch(e){console.error(e);}
}

function renderMilkSummary(sumData){
  const tag=_selAnimal;
  const s=sumData[tag]||{week:0,month:0,total:0};
  document.getElementById('milk-summary').innerHTML=`
    <div class="sum-box"><div class="sv">${s.week.toFixed(1)}L</div><div class="sl">इस हफ्ते</div></div>
    <div class="sum-box"><div class="sv">${s.month.toFixed(1)}L</div><div class="sl">इस महीने</div></div>
    <div class="sum-box"><div class="sv">${s.total.toFixed(1)}L</div><div class="sl">कुल दर्ज</div></div>`;
}

function renderMilkChart(hist){
  const last14=[...hist].reverse().slice(-14);
  const max=Math.max(...last14.map(h=>h.total_l),1);
  const wrap=document.getElementById('milk-chart');
  if(last14.length===0){wrap.innerHTML='<div class="empty-state">अभी तक कोई डेटा नहीं।</div>';return;}
  wrap.innerHTML=last14.map(h=>{
    const pct=Math.round((h.total_l/max)*100);
    const d=h.date.slice(5);
    return `<div class="chart-bar-row">
      <div class="chart-bar-label">${d}</div>
      <div class="chart-bar-track"><div class="chart-bar-fill" style="width:${pct}%"></div>
        <div class="chart-bar-val">${h.total_l.toFixed(1)}L</div></div>
    </div>`;
  }).join('');
}

function renderMilkTable(hist){
  const tbody=document.getElementById('milk-tbody');
  if(hist.length===0){tbody.innerHTML='<tr><td colspan="5" style="text-align:center;color:var(--muted);padding:20px">कोई रिकॉर्ड नहीं</td></tr>';return;}
  tbody.innerHTML=hist.map(h=>`
    <tr>
      <td>${h.date}</td><td>${h.animal_tag}</td>
      <td>${h.morning_l.toFixed(1)}L</td><td>${h.evening_l.toFixed(1)}L</td>
      <td><strong>${h.total_l.toFixed(1)}L</strong></td>
    </tr>`).join('');
}

// ═══════════════════════════════════════════════════════
// TAB 3 — VACCINATION
// ═══════════════════════════════════════════════════════
async function addVaccination(){
  const tag=document.getElementById('v-tag').value.trim();
  const vac=document.getElementById('v-vac').value;
  const date=document.getElementById('v-date').value;
  if(!tag||!vac||!date){toast('सभी जरूरी जानकारी भरें');return;}
  try{
    const r=await fetch('/api/vaccinations',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({phone:PHONE,animal_tag:tag,vaccine_name:vac,last_given:date})});
    const d=await r.json();
    if(r.ok){
      toast('✅ '+d.message);
      document.getElementById('v-tag').value='';
      document.getElementById('v-date').value='';
      loadVaccinations();
    }else{toast('❌ '+d.error);}
  }catch(e){toast('❌ कनेक्शन में समस्या');}
}

async function loadVaccinations(){
  try{
    const r=await fetch(`/api/vaccinations?phone=${encodeURIComponent(PHONE)}`);
    const data=await r.json();
    renderVacList(data);
  }catch(e){console.error(e);}
}

function renderVacList(records){
  const wrap=document.getElementById('vac-list');
  if(records.length===0){wrap.innerHTML='<div class="empty-state">कोई रिकॉर्ड नहीं। ऊपर से टीका दर्ज करें।</div>';return;}
  const today=new Date().toISOString().slice(0,10);
  const soon=new Date(Date.now()+7*864e5).toISOString().slice(0,10);
  wrap.innerHTML=records.map(r=>{
    let cls='ok',badge='✅ समय पर',badgeCls='ok';
    if(r.next_due<today){cls='overdue';badge='🚨 अतिदेय';badgeCls='overdue';}
    else if(r.next_due<=soon){cls='soon';badge='⚠️ जल्द';badgeCls='soon';}
    return `<div class="vac-item ${cls}">
      <div class="vac-info">
        <div class="vi-name">💉 ${r.vaccine_name} — ${r.animal_tag}</div>
        <div class="vi-sub">अंतिम: ${r.last_given} | अगला: <strong>${r.next_due}</strong></div>
      </div>
      <div class="vac-badge ${badgeCls}">${badge}</div>
    </div>`;
  }).join('');
}

// ═══════════════════════════════════════════════════════
// TAB 4 — VET BOOKING
// ═══════════════════════════════════════════════════════
function setDefaultDate(){
  const d=new Date();d.setDate(d.getDate()+1);
  const iso=d.toISOString().slice(0,10);
  document.getElementById('b-date').value=iso;
  loadSlots();
}

async function loadSlots(){
  const date=document.getElementById('b-date').value;
  if(!date)return;
  _selSlot=null;
  const wrap=document.getElementById('slot-grid');
  wrap.innerHTML='<div style="font-size:12px;color:var(--muted);grid-column:1/-1">लोड हो रहा है...</div>';
  try{
    const r=await fetch(`/api/vet/slots?date=${date}`);
    const d=await r.json();
    wrap.innerHTML=d.slots.map(s=>{
      const cls=s.available?'available':'booked';
      return `<button class="slot-btn ${cls}" ${s.available?`onclick="selectSlot('${s.time}',this)"`:''}>
        ${s.time}${s.available?'':' ❌'}
      </button>`;
    }).join('');
  }catch(e){wrap.innerHTML='<div style="font-size:12px;color:var(--red);grid-column:1/-1">स्लॉट लोड नहीं हुए।</div>';}
}

function selectSlot(time,btn){
  _selSlot=time;
  document.querySelectorAll('.slot-btn.available,.slot-btn.selected').forEach(b=>{
    b.classList.remove('selected');b.classList.add('available');
  });
  btn.classList.remove('available');btn.classList.add('selected');
}

async function bookVet(){
  const date=document.getElementById('b-date').value;
  const name=document.getElementById('b-name').value.trim();
  const animal=document.getElementById('b-animal').value.trim();
  const complaint=document.getElementById('b-complaint').value.trim();
  if(!date||!_selSlot){toast('तारीख और समय चुनें');return;}
  try{
    const r=await fetch('/api/vet/book',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({phone:PHONE,farmer_name:name,animal_tag:animal,complaint,slot_date:date,slot_time:_selSlot})});
    const d=await r.json();
    if(r.ok){
      toast('✅ बुकिंग पक्की!');
      document.getElementById('b-name').value='';
      document.getElementById('b-animal').value='';
      document.getElementById('b-complaint').value='';
      _selSlot=null;
      loadSlots();loadMyBookings();
    }else{toast('❌ '+(d.error||'बुकिंग नहीं हुई'));}
  }catch(e){toast('❌ कनेक्शन में समस्या');}
}

async function loadMyBookings(){
  try{
    const r=await fetch(`/api/vet/bookings/${encodeURIComponent(PHONE)}`);
    const data=await r.json();
    renderBookings(data);
  }catch(e){console.error(e);}
}

function renderBookings(list){
  const wrap=document.getElementById('my-bookings');
  if(list.length===0){wrap.innerHTML='<div class="empty-state">अभी कोई बुकिंग नहीं।</div>';return;}
  wrap.innerHTML=list.map(b=>{
    const cls=b.booking_status==='cancelled'?'cancelled':b.payment_status==='paid'?'':'pending';
    const payIcon=b.payment_status==='paid'?'✅ भुगतान हुआ':'⏳ भुगतान बाकी';
    const statusLabel={confirmed:'📅 निश्चित',cancelled:'❌ रद्द',completed:'✅ पूर्ण'}[b.booking_status]||b.booking_status;
    return `<div class="booking-card ${cls}" style="margin-bottom:10px">
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px">
        <strong>#${b.id} — ${b.slot_date} ${b.slot_time} बजे</strong>
        <span>${statusLabel}</span>
      </div>
      <div style="font-size:12px;color:var(--muted);margin-top:4px">
        पशु: ${b.animal_tag||'N/A'} | ₹${b.amount} | ${payIcon}
      </div>
      ${b.complaint?`<div style="font-size:12px;margin-top:4px">समस्या: ${b.complaint}</div>`:''}
      ${b.booking_status==='confirmed'?`<button class="btn btn-red" style="margin-top:8px;padding:6px 14px;font-size:12px" onclick="cancelBooking(${b.id})">रद्द करें</button>`:''}
    </div>`;
  }).join('');
}

async function cancelBooking(id){
  if(!confirm('क्या आप बुकिंग रद्द करना चाहते हैं?'))return;
  try{
    const r=await fetch(`/api/vet/bookings/${id}/cancel`,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({phone:PHONE})});
    const d=await r.json();
    if(r.ok){toast('✅ '+d.message);loadMyBookings();}
    else{toast('❌ '+(d.error||'रद्द नहीं हुई'));}
  }catch(e){toast('❌ कनेक्शन में समस्या');}
}

// ── Init ─────────────────────────────────────────────────────────────────────
(async()=>{
  // Set today's date as default for milk log
  document.getElementById('m-date').value=new Date().toISOString().slice(0,10);
  document.getElementById('v-date').value=new Date().toISOString().slice(0,10);
  try{
    const r=await fetch('/api/health');const d=await r.json();
    if(d.status!=='ok')document.getElementById('sdot').style.background='#f87171';
  }catch{document.getElementById('sdot').style.background='#f87171';}
})();
</script>
</body>
</html>"""

if __name__ == "__main__":
    import webbrowser, threading, time
    port = int(os.environ.get("PORT", 5000))
    def _open():
        time.sleep(1.4)
        webbrowser.open(f"http://localhost:{port}")
    threading.Thread(target=_open, daemon=True).start()
    print(f"\n{'='*55}")
    print(f"  🐄  PashuMitra AI  →  http://localhost:{port}")
    print(f"{'='*55}\n")
    flask_app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
