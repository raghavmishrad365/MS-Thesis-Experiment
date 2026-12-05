Untidy narratives: 105 of 3600 (2.9%); 103 outside the blind sample

| Instances | Dataset | Model | Precision | N | Untidy | Share | Kinds |
|---|---|---|---|---|---|---|---|
| core | dry_bean | llama3_8b | FP16 | 200 | 0 | 0.0% | {} |
| core | dry_bean | llama3_8b | INT4 | 200 | 0 | 0.0% | {} |
| core | dry_bean | llama3_8b | INT8 | 200 | 0 | 0.0% | {} |
| core | dry_bean | phi3_mini | FP16 | 200 | 0 | 0.0% | {} |
| core | dry_bean | phi3_mini | INT4 | 200 | 28 | 14.0% | {'stray_text': 26, 'not_five_named': 12, 'cut_off': 5, 'unrecognised_name': 2} |
| core | dry_bean | phi3_mini | INT8 | 200 | 0 | 0.0% | {} |
| core | online_shoppers | llama3_8b | FP16 | 300 | 17 | 5.7% | {'not_five_named': 17} |
| core | online_shoppers | llama3_8b | INT4 | 300 | 24 | 8.0% | {'not_five_named': 24} |
| core | online_shoppers | llama3_8b | INT8 | 300 | 15 | 5.0% | {'not_five_named': 15} |
| core | online_shoppers | phi3_mini | FP16 | 300 | 3 | 1.0% | {'missing_direction': 3} |
| core | online_shoppers | phi3_mini | INT4 | 300 | 14 | 4.7% | {'stray_text': 7, 'not_five_named': 2, 'missing_direction': 7} |
| core | online_shoppers | phi3_mini | INT8 | 300 | 3 | 1.0% | {'missing_direction': 3} |
| crosscheck | online_shoppers | phi3_mini | BNB4 | 200 | 1 | 0.5% | {'missing_direction': 1} |
| crosscheck | online_shoppers | phi3_mini | BNB8 | 200 | 0 | 0.0% | {} |
| crosscheck | online_shoppers | phi3_mini | HF16 | 200 | 0 | 0.0% | {} |
