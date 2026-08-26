import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")
from modules.email_notification_service import get_email_service
result = get_email_service().send_test_alert()
print(result)
