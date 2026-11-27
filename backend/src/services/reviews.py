from fastapi import HTTPException
from sqlalchemy import select

from src.constants.workflow import Decision, RunStatus
from src.models.review import Review
from src.models.run import Run
from src.services.audit import record
from src.utils.time import utc_stamp


def review_info(review):
    return {'run_id': review.run_id, 'decision': review.decision, 'note': review.note, 'created_at': review.created_at}


def submit(session, run_id, payload, actor):
    run = session.scalar(select(Run).where(Run.id == run_id).with_for_update())
    if not run:
        raise LookupError('找不到运行')
    if run.status != RunStatus.COMPLETED or session.get(Review, run_id):
        raise HTTPException(409, '仅可复核一次，且计算必须成功完成')

    result = run.result if isinstance(run.result, dict) else {}
    signoff = {}
    for key in ('signoff', 'handoff_signoff', 'handoff_plan', 'handoff', 'isolation', 'isolation_plan', 'plan'):
        candidate = result.get(key)
        if isinstance(candidate, dict):
            signoff = candidate
            break

    def explicit_false(value):
        if value is None or value is False or value == 0:
            return True
        return isinstance(value, str) and value.strip().lower() in {'false', '0', 'no', 'none', '不可签', '无解'}

    signable = result.get('signable', signoff.get('signable', True))
    feasible = result.get('feasible', signoff.get('feasible', True))
    if payload.decision == Decision.APPROVED and (explicit_false(signable) or explicit_false(feasible)):
        reason = signoff.get('reason') or result.get('error') or '整班隔离后未守住训练/留出样本底线，或不存在满足条件的保留班组合'
        raise HTTPException(409, f'当前交班清单不可签核通过：{reason}')

    review = Review(run_id=run_id, reviewer_id=actor.id, decision=payload.decision,
                    note=payload.note, created_at=utc_stamp())
    session.add(review)
    record(session, 'review.' + payload.decision, run_id, actor.id)
    session.commit()
    return review_info(review)
