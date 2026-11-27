"""Local evaluation language. This module is excluded from every Colab bundle."""
HELD_PROMPTS={
    "weather":"{day}의 여행지를 {city}(으)로 정했어. 비가 올지 예보부터 확인하고 싶어.",
    "route":"{origin}에서 출발하는 사람이 {destination}에 가야 해. 이용할 수 있는 교통 경로를 보여 줘.",
    "meeting":"달력에 새 항목을 만들자. 제목은 {subject}, 일자는 {day}.",
    "book":"서명 {title}로 도서관 자료 목록을 검색해 줘.",
    "timer":"{minutes}분 뒤에 울리도록 카운트다운을 걸어 줘.",
    "remind":"{clock} 알림에 {subject}라고 띄우고 싶어.",
    "translate":"원문은 {phrase}이고 번역해서 받고 싶은 언어는 {language}야.",
    "currency":"{source_ccy} 기준으로 {amount}가 있어. {dest_ccy} 기준의 가치로 바꿔서 보고 싶어.",
    "parcel":"내 배송 조회 번호 {tracking}로 현재 위치를 찾아 줘.",
    "music":"곡명이 {title}인 음악의 길이를 확인해 줘.",
    "sort":"수열 {values}를 {descending} 방향으로 늘어놔 줘.",
    "room":"프로젝터는 {projector}. {people}명이 들어갈 회의실 후보를 검색해 줘.",
    "distance":"출발지는 {origin}, 목적지는 {destination}. 걸어서 이동할 거리가 궁금해.",
    "study":"스터디룸 예약을 넣고 싶어. {day}에 {people}명이 함께 쓸 예정이야.",
    "museum":"이번 나들이는 {city}로 가. 그곳의 박물관에서 진행 중인 전시를 조회해 줘.",
}

GOAL_PROMPTS={
    "amount":('이 비용들을 결산하려고 해. {pairs}. 각각 뒤에 적은 메모에 식을 풀어 얻은 금액만 남겨 줄래?',),
    "handoff":('인수인계 자료를 모으고 있어. {pairs}. 각 표가 불러오는 실제 안내 내용을 짝지은 보관 메모에 옮겨 줄래?',),
    "review":('정산 기준액을 {limit}원으로 잡았어. {pairs}. 기준액을 포함해 그보다 큰 견적은 확인 할 일로, 적은 견적은 장부에 확정 금액으로 처리해 줘.',),
}
