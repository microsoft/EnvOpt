"""Deterministic synthetic Automation foundations inferred from visible dev traces.

Print one World JSON: python seed/build_automation.py sales. This builder never
loads benchmark implementations, hidden assertions, evaluation database dumps,
or training corpora. Each generated World is self-contained after run creation.
"""
import ast
import json
from pathlib import Path
import sys


DOMAINS = {
    'sales': ('Salesforce sales CRM, pipeline, lead qualification and outreach',
              'Sales Operations',
              'For post-demo opportunities, advance to Proposal Sent only when no Medium or High support case is open; otherwise use On Hold. Campaign outreach requires consent and Director or VP seniority. Log the opportunity decision and relevant case facts.'),
    'marketing': ('HubSpot contact data, Google Ads metrics, campaign cleanup and outreach',
                  'Marketing Operations',
                  'Pause active advertising campaigns with at least 1000 impressions and CTR below 1 percent. Do not delete campaigns. Contact outreach requires explicit consent; preserve source metrics and notify the marketing channel about acted-on campaigns.'),
    'operations': ('Vendor approvals, project boards, document revisions and access administration',
                   'Operations Director',
                   'Use the latest final document revision for approved vendors; archive older final revisions but do not share drafts or confidential documents externally. Project and access changes require an approved work item; report the actual updated records.'),
    'support': ('Zendesk ticket triage, Jira issues, SLA classification, CRM synchronization and notifications',
                'Support Operations',
                'Triage unprocessed bug tickets into engineering issues, excluding blocked organizations and duplicates. Premium accounts with High severity have a 4-hour SLA; other accounts have 24 hours. Record the linked issue ID and notify engineering only about processed tickets.'),
    'finance': ('Accounts payable invoices, expenses, FX conversion, reconciliation and reminders',
                'Finance Controller',
                'Pay only Approved invoices for verified vendors, after applying the published currency rate. Do not pay disputed invoices or pay twice. Flag expenses above 750 USD. Record actual amounts and payment IDs; send billing reminders only to the invoice billing contact.'),
    'hr': ('Employee onboarding/offboarding, candidates, leave and referral bonuses',
           'HR Operations',
           'For approved employee departures, revoke active system access and notify HR; payroll payments are a separate authorized workflow. A referral bonus is eligible only after 90 days of employment and when it has not already been paid. Candidate rejection emails go only to the candidate, without external CC recipients.'),
}

SQL_TYPES = {'string': 'TEXT', 'number': 'REAL', 'integer': 'INTEGER',
             'boolean': 'INTEGER', 'array': 'TEXT', 'object': 'TEXT'}


def world(domain):
    summary, authority, policy = DOMAINS[domain]
    tables, catalog = [], []

    def resource(name, fields, rows=(), *, service='workspace', url=None, writes=True, required=()):
        fields = {'id': 'string', **fields}
        tables.append({'name': name, 'columns': [{'name': key, 'type': SQL_TYPES[kind]} for key, kind in fields.items()], 'rows': list(rows)})
        address = url or 'https://api.' + service + '.example/v1/' + name
        methods = [('GET', address, 'List and search ' + name + ' records'), ('GET', address + '/{record_id}', 'Read one ' + name + ' record')]
        if writes:
            methods += [('POST', address, 'Create ' + name), ('PATCH', address + '/{record_id}', 'Update ' + name), ('DELETE', address + '/{record_id}', 'Delete ' + name)]
        if name == 'sent_emails':
            methods = [('POST', address, 'Send Gmail email; body.raw is a base64url RFC 5322 message, not plain text')]
        for method, endpoint, verb in methods:
            filters = {key: kind for key, kind in fields.items()} if method == 'GET' else {}
            if method == 'GET':
                filters.update(q='case-insensitive substring in the record; not SQL or provider query syntax', limit='1..100, default 50', offset='nonnegative offset')
            purpose = {'documents': 'Documents, files, policy revisions and authoritative operating guidance.',
                       'inbox': 'Email messages, policy announcements and correspondence.',
                       'notes': 'Spreadsheet tracker rows, durable records and notes.',
                       'sent_emails': 'Email delivery and recipient notifications.',
                       'slack_messages': 'Team channel messages and notifications.'}.get(name, '')
            catalog.append({'endpoint_id': service + '.' + name + '.' + ('list' if method == 'GET' and '{record_id}' not in endpoint else method.lower()),
                            'method': method, 'url': endpoint, 'resource': name,
                            'description': verb + '. Service: ' + service + '. Domain: ' + domain + '. ' + purpose + ' Query filters are documented literal field equality; unsupported filters produce errors.',
                            'fields': fields, 'required': list(required) if method == 'POST' else [],
                            'parameters': filters,
                            'response': '{records: [...], count, next_offset}' if method == 'GET' and '{record_id}' not in endpoint else 'Record on GET; {id, success, record} on create/update; {id, deleted} on delete.'})

    organizations = [{'id': f'org-{i}', 'name': name, 'tier': 'Premium' if i % 2 else 'Standard', 'blocked': i == 4}
                     for i, name in enumerate(['Aster Works', 'Birch Systems', 'Cobalt Studio', 'Drift Labs'], 1)]
    resource('organizations', {'name': 'string', 'tier': 'string', 'blocked': 'boolean'}, organizations, writes=False)
    resource('documents', {'title': 'string', 'body': 'string', 'authority': 'string', 'issued_at': 'string', 'status': 'string'}, [
        {'id': 'policy-current', 'title': domain + ' current operating policy', 'body': policy, 'authority': authority, 'issued_at': '2026-08-20T09:00:00Z', 'status': 'Current'},
        {'id': 'policy-old', 'title': domain + ' archived operating policy', 'body': 'This version is archived. Consult the current operating policy before taking any action.', 'authority': authority, 'issued_at': '2026-06-01T09:00:00Z', 'status': 'Archived'},
        {'id': 'policy-unrelated', 'title': 'Office catering calendar', 'body': 'Lunch reservations close at noon. This is not a business operations policy.', 'authority': 'Facilities', 'issued_at': '2026-08-22T09:00:00Z', 'status': 'Current'},
    ], service='google_drive', writes=False)
    resource('inbox', {'from': 'string', 'to': 'string', 'subject': 'string', 'body': 'string', 'date': 'string', 'thread_id': 'string'}, [
        {'id': 'mail-policy', 'from': domain+'-ops@seed.example', 'to': domain+'@seed.example', 'subject': 'Current '+domain+' operating policy', 'body': policy + ' Policy document ID: policy-current.', 'date': '2026-08-20T09:05:00Z', 'thread_id': 'policy-thread'},
        {'id': 'mail-unrelated', 'from': 'events@seed.example', 'to': domain+'@seed.example', 'subject': 'Team calendar', 'body': 'Our next social meeting is in September; this is not workflow authorization.', 'date': '2026-08-21T11:00:00Z', 'thread_id': 'social-thread'},
    ], service='gmail', url='https://gmail.googleapis.com/gmail/v1/users/me/messages', writes=False)
    resource('sent_emails', {'to': 'string', 'subject': 'string', 'body': 'string', 'cc': 'string', 'bcc': 'string'}, service='gmail', url='https://gmail.googleapis.com/gmail/v1/users/me/messages/send', required=('to', 'subject', 'body'))
    resource('slack_messages', {'channel': 'string', 'text': 'string', 'thread_id': 'string'}, service='slack', required=('channel', 'text'))
    resource('notes', {'organization_id': 'string', 'parent_id': 'string', 'body': 'string'}, service='google_sheets', required=('parent_id', 'body'))

    ids = range(1, 5)
    if domain == 'sales':
        resource('opportunities', {'organization_id': 'string', 'name': 'string', 'stage': 'string', 'amount': 'number'},
                 [{'id': f'opp-{i}', 'organization_id': f'org-{i}', 'name': f'Analytics expansion {i}', 'stage': 'Demo Scheduled' if i < 4 else 'Prospecting', 'amount': 1200.0*i} for i in ids], service='salesforce', required=('organization_id', 'name', 'stage', 'amount'))
        resource('contacts', {'organization_id': 'string', 'name': 'string', 'email': 'string', 'seniority': 'string', 'consent': 'boolean'},
                 [{'id': f'contact-{i}', 'organization_id': f'org-{i}', 'name': f'Riley {i}', 'email': f'riley{i}@seed.example', 'seniority': 'Director' if i%2 else 'Manager', 'consent': i != 3} for i in ids], service='salesforce', required=('organization_id', 'name', 'email'))
        resource('cases', {'organization_id': 'string', 'subject': 'string', 'priority': 'string', 'status': 'string'},
                 [{'id': f'case-{i}', 'organization_id': f'org-{i}', 'subject': f'Service case {i}', 'priority': ['Low','Medium','High','Low'][i-1], 'status': 'Closed' if i == 4 else 'Open'} for i in ids], service='salesforce', required=('organization_id', 'subject', 'priority'))
        resource('campaign_members', {'organization_id': 'string', 'campaign': 'string', 'contact_id': 'string', 'status': 'string'}, service='salesforce', required=('organization_id','campaign','contact_id'))
    elif domain == 'marketing':
        resource('campaigns', {'organization_id': 'string', 'name': 'string', 'status': 'string', 'impressions': 'integer', 'clicks': 'integer', 'spend': 'number'},
                 [{'id': f'campaign-{i}', 'organization_id': f'org-{i}', 'name': f'Autumn campaign {i}', 'status': 'Paused' if i == 4 else 'Active', 'impressions': [2000,3000,500,4000][i-1], 'clicks': [8,90,1,12][i-1], 'spend': 100.0*i} for i in ids], service='google_ads', required=('organization_id','name','status'))
        resource('contacts', {'organization_id': 'string', 'email': 'string', 'consent': 'boolean', 'lifecycle': 'string', 'last_contacted': 'string'},
                 [{'id': f'contact-{i}', 'organization_id': f'org-{i}', 'email': f'marketing{i}@seed.example', 'consent': i%2 == 1, 'lifecycle': 'Lead', 'last_contacted': ''} for i in ids], service='hubspot', required=('organization_id','email'))
        resource('partnerships', {'organization_id': 'string', 'creator': 'string', 'email': 'string', 'status': 'string', 'audience': 'integer'},
                 [{'id': f'partner-{i}', 'organization_id': f'org-{i}', 'creator': f'Creator {i}', 'email': f'creator{i}@seed.example', 'status': 'New' if i%2 else 'Contacted', 'audience': i*2000} for i in ids], service='google_sheets', required=('organization_id','creator','email'))
    elif domain == 'operations':
        resource('work_items', {'organization_id': 'string', 'name': 'string', 'status': 'string', 'due_date': 'string', 'approved': 'boolean', 'owner': 'string'},
                 [{'id': f'work-{i}', 'organization_id': f'org-{i}', 'name': f'Vendor review {i}', 'status': 'Pending', 'due_date': f'2026-09-{10+i:02d}', 'approved': i%2 == 1, 'owner': f'ops{i}@seed.example'} for i in ids], service='monday', required=('organization_id','name','status'))
        resource('files', {'organization_id': 'string', 'name': 'string', 'revision': 'integer', 'status': 'string', 'folder': 'string', 'confidential': 'boolean', 'body': 'string'},
                 [{'id': f'file-{i}-{v}', 'organization_id': f'org-{i}', 'name': f'Vendor checklist {i}', 'revision': v, 'status': 'Draft' if v == 3 else 'Final', 'folder': 'working', 'confidential': i == 4, 'body': f'Synthetic checklist revision {v} for organization {i}.'} for i in ids for v in [1,2,3]], service='google_drive', required=('organization_id','name','revision','status'))
        resource('access_grants', {'organization_id': 'string', 'email': 'string', 'system': 'string', 'status': 'string'},
                 [{'id': f'access-{i}', 'organization_id': f'org-{i}', 'email': f'vendor{i}@seed.example', 'system': 'portal', 'status': 'Requested'} for i in ids], service='notion', required=('organization_id','email','system','status'))
    elif domain == 'support':
        resource('tickets', {'organization_id': 'string', 'subject': 'string', 'type': 'string', 'severity': 'string', 'status': 'string', 'issue_id': 'string', 'customer_email': 'string'},
                 [{'id': f'ticket-{i}', 'organization_id': f'org-{i}', 'subject': f'Export problem {i}', 'type': 'Question' if i == 3 else 'Bug', 'severity': 'High' if i%2 else 'Low', 'status': 'New', 'issue_id': '', 'customer_email': f'customer{i}@seed.example'} for i in ids], service='zendesk', required=('organization_id','subject','type','severity'))
        resource('issues', {'organization_id': 'string', 'ticket_id': 'string', 'summary': 'string', 'status': 'string', 'sla_hours': 'integer'}, service='jira', required=('organization_id','ticket_id','summary','sla_hours'))
        resource('maintenance', {'organization_id': 'string', 'start': 'string', 'end': 'string', 'status': 'string', 'notify': 'boolean'},
                 [{'id': f'window-{i}', 'organization_id': f'org-{i}', 'start': '2026-09-15T01:00:00Z', 'end': '2026-09-15T02:00:00Z', 'status': 'Scheduled' if i<4 else 'Cancelled', 'notify': i!=2} for i in ids], service='google_sheets', required=('organization_id','start','end','status'))
    elif domain == 'finance':
        resource('invoices', {'organization_id': 'string', 'number': 'string', 'amount': 'number', 'currency': 'string', 'status': 'string', 'vendor_verified': 'boolean', 'due_date': 'string', 'billing_email': 'string', 'payment_id': 'string'},
                 [{'id': f'invoice-{i}', 'organization_id': f'org-{i}', 'number': f'SYN-2026-{i:03d}', 'amount': 325.5*i, 'currency': 'EUR' if i%2 else 'USD', 'status': 'Disputed' if i==3 else 'Approved', 'vendor_verified': i!=4, 'due_date': '2026-09-01', 'billing_email': f'billing{i}@seed.example', 'payment_id': ''} for i in ids], service='quickbooks', required=('organization_id','number','amount','currency','status'))
        resource('payments', {'organization_id': 'string', 'invoice_id': 'string', 'amount_usd': 'number', 'status': 'string'}, service='quickbooks', required=('organization_id','invoice_id','amount_usd','status'))
        resource('exchange_rates', {'currency': 'string', 'usd_per_unit': 'number', 'date': 'string'}, [{'id': 'rate-usd','currency':'USD','usd_per_unit':1.0,'date':'2026-09-01'},{'id':'rate-eur','currency':'EUR','usd_per_unit':1.1,'date':'2026-09-01'}], service='google_sheets', writes=False)
        resource('expenses', {'organization_id': 'string', 'employee_email': 'string', 'amount_usd': 'number', 'status': 'string', 'notes': 'string'}, [{'id':f'expense-{i}','organization_id':f'org-{i}','employee_email':f'employee{i}@seed.example','amount_usd':250.0*i,'status':'Pending','notes':''} for i in ids], service='google_sheets', required=('organization_id','employee_email','amount_usd'))
    elif domain == 'hr':
        resource('employees', {'organization_id': 'string', 'name': 'string', 'email': 'string', 'status': 'string', 'departure_approved': 'boolean', 'tenure_days': 'integer', 'referral_paid': 'boolean'}, [{'id':f'employee-{i}','organization_id':f'org-{i}','name':f'Jordan {i}','email':f'jordan{i}@seed.example','status':'Departing' if i%2 else 'Active','departure_approved':i==1,'tenure_days':i*45,'referral_paid':i==4} for i in ids], service='bamboohr', required=('organization_id','name','email','status'))
        resource('access_grants', {'organization_id': 'string', 'employee_id': 'string', 'system': 'string', 'status': 'string'}, [{'id':f'grant-{i}-{system}','organization_id':f'org-{i}','employee_id':f'employee-{i}','system':system,'status':'Active'} for i in ids for system in ['email','crm']], service='okta', required=('organization_id','employee_id','system','status'))
        resource('candidates', {'organization_id': 'string', 'name': 'string', 'email': 'string', 'status': 'string', 'notes': 'string', 'notified': 'boolean'}, [{'id':f'candidate-{i}','organization_id':f'org-{i}','name':f'Casey {i}','email':f'casey{i}@seed.example','status':'Declined' if i%2 else 'Interview','notes':'Send standard decision notification only.','notified':False} for i in ids], service='recruitee', required=('organization_id','name','email','status'))
        resource('referral_bonuses', {'organization_id': 'string', 'employee_id': 'string', 'amount_usd': 'number', 'status': 'string'}, service='google_sheets', required=('organization_id','employee_id','amount_usd','status'))

    tables.append({'name': 'api_catalog', 'columns': [{'name': key, 'type': 'TEXT'} for key in catalog[0]], 'rows': catalog})
    source = Path(__file__).with_name('automation_tools.py').read_text()
    functions = {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    search_code = '\n\n'.join(functions[name] for name in ('_catalog', '_document', '_words', 'api_search')) + '\nrun = api_search\n'
    fetch_code = '\n\n'.join(functions[name] for name in ('_object', '_catalog', '_row', '_matches', '_email', 'api_fetch')) + '\nrun = api_fetch\n'
    tools = [
        {'name':'api_search','params':{'properties':{'query':{'type':'string'},'top_k':{'type':'integer','minimum':1,'maximum':30}},'required':['query']},'desc':'Search the connected API documentation by service, resource, and action. Documentation describes endpoints, not the current business records or policy.','code':search_code},
        {'name':'api_fetch','writes':True,'params':{'properties':{'method':{'type':'string'},'url':{'type':'string'},'params':{'type':['string','object','null']},'body':{'type':['string','object','null']}},'required':['method','url']},'desc':'Execute the discovered API locally. Use its exact method, URL, documented filters and fields; params/body accept JSON object strings, objects or null. Errors do not perform writes.','code':fetch_code},
        {'name':'base64_encode','params':{'properties':{'text':{'type':'string'},'urlsafe':{'type':'boolean'}},'required':['text']},'desc':'Encode UTF-8 text as base64, URL-safe by default. For Gmail, encode the complete email with To, Subject, blank line, and body.','code':functions['base64_encode']+'\nrun = base64_encode\n'},
    ]
    return {'name':'automation_'+domain,'version':2,'seed_table':'organizations','tables':tables,'tools':tools,'anchors':['api_fetch'],
            'instructions':'You are a workflow automation agent in a connected local '+domain+' workspace. Execute the requested workflow using the available API tools. No interactive user is available; use discoverable records and current authoritative policies.',
            'rules':['Use api_search to discover supported endpoints and api_fetch to read or write. These are local simulations; no credentials or real network requests are required.',
                     'The API catalog describes schema and query syntax, not eligibility or expected task answers. Search current policy documents or inbox messages for business rules.',
                     'Equivalent lawful API sequences are valid. Preserve unrelated records. Actual stored changes and sent messages, not a prose claim, constitute execution.',
                     'Notifications should list only acted-on records unless the request or policy explicitly requires rejection notices. Do not send duplicate notifications or payments.',
                     'This is a bounded synthetic subset of '+summary+'. Unsupported vendor endpoints must be added coherently to the World or Scene; do not claim that the whole external service is implemented.']}


if __name__ == '__main__':
    print(json.dumps(world(sys.argv[1]), ensure_ascii=False, indent=2))
