import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_results


class EvidenceTests(unittest.TestCase):
    def test_complete_report(self):
        output = io.StringIO()
        with redirect_stdout(output):
            check_results.main()
        for expected in ('45.50% lower', '9.07% lower', '5.65% lower', '13,440 timings', 'NO-GO: 139'):
            self.assertIn(expected, output.getvalue())

    def test_inclusive_percentile(self):
        self.assertAlmostEqual(check_results.percentile99([0, 10, 20, 30]), 29.7)

    def test_invalid_timing(self):
        for timing in ('nan', 'inf', '0', '-1'):
            content = f'model,order,iteration,wall_ms\nfp,forward,0,{timing}\n'
            with self.subTest(timing=timing), patch.object(Path, 'open', return_value=io.StringIO(content)):
                with self.assertRaisesRegex(ValueError, 'Invalid CPU timing'):
                    check_results.check_cpu()
