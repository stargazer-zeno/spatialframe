"""Browser acceptance checks for the offline two-case adjudication form.

Usage: python scripts/annotation/check_pose_adjudication.py --page HTML --out NEW_JSON.
Inputs generated HTML; outputs verification metadata only. Synthetic decisions
and downloads stay in a temporary directory and are never human submissions.
"""
import argparse
import json
from pathlib import Path
import tempfile

from playwright.sync_api import sync_playwright


def check(page_path):
    with tempfile.TemporaryDirectory(prefix='pose_adjudication_test_') as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=['--no-sandbox'])
        page = browser.new_page(accept_downloads=True)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(Path(page_path).resolve().as_uri())
        page.wait_for_function('images.length===2 && images.every(i=>i.complete && i.naturalWidth>0)')
        assert page.locator('canvas').count() == 2
        page.locator('#export').click()
        assert '审核人' in page.locator('#status').inner_text()
        page.locator('#reviewer').fill('AUTOMATED_TEST_NOT_HUMAN')
        page.locator('#export').click()
        assert '第1例' in page.locator('#status').inner_text()
        for i, answer in enumerate(('right', 'left')):
            page.locator(f'#body_{i}').select_option(answer)
            page.locator(f'#target_{i}').select_option('keep')
            page.locator(f'#keypoints_{i}').select_option('keep')
            page.locator(f'#notes_{i}').fill('Synthetic browser test; not an annotation.')
            page.locator(f'#confirmed_{i}').check()
        with page.expect_download() as event:
            page.locator('#export').click()
        saved = Path(temp)/'synthetic.json'
        event.value.save_as(saved)
        submission = json.loads(saved.read_text())
        assert submission['reviewer_id'] == 'AUTOMATED_TEST_NOT_HUMAN'
        assert submission['evidence_verified'] is False
        assert [r['status'] for r in submission['decisions']] == ['adjudicated', 'needs_followup']
        assert submission['decisions'][1]['endpoint_conflict_remaining'] is True
        assert all(r['confirmed_at'] for r in submission['decisions'])
        page.locator('#notes_0').fill('Edited synthetic note.')
        assert not page.locator('#confirmed_0').is_checked()
        page.locator('#mode_0').select_option('point')
        page.locator('#point_0').select_option('left_ankle')
        canvas = page.locator('#canvas_0')
        box = canvas.bounding_box()
        canvas.click(position={'x': box['width']/2, 'y': box['height']/2})
        point, size = page.evaluate('[drafts[0].keypoints.left_ankle,[canvases[0].width,canvases[0].height]]')
        assert abs(point[0]-size[0]/2) < 1 and abs(point[1]-size[1]/2) < 1
        assert page.locator('#keypoints_0').input_value() == 'edited'
        page.locator('#clear_0').click()
        assert page.evaluate('drafts[0].keypoints.left_ankle') is None
        page.locator('#reset_0').click()
        assert page.evaluate('JSON.stringify(drafts[0].keypoints)===JSON.stringify(packet.rows[0].keypoints)')
        page.locator('#keypoints_0').select_option('edited')
        page.locator('#target_0').select_option('keep')
        page.locator('#confirmed_0').check()
        page.locator('#export').click()
        assert '实际改动不一致' in page.locator('#status').inner_text()
        page.locator('#keypoints_0').select_option('keep')
        page.locator('#confirmed_0').check()
        page.locator('#summary').click()
        assert json.loads(page.locator('#summaryText').input_value())['packet_id'] == submission['packet_id']
        assert not errors
        browser.close()
    return dict(offline_images=2, empty_form_rejected=True, synthetic_export_validated=True,
        unresolved_conflict_preserved=True, edits_invalidate_confirmation=True,
        point_coordinate_scaling=True, clear_and_reset=True, unchanged_edit_rejected=True,
        copyable_summary=True, page_errors=errors, human_submission_created=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--page', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = check(args.page)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
